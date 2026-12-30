"""BPB by position inside the block (mozaik.eval.blocks)."""

import json
import math

import numpy as np
import pytest
import torch

from block_modes import tiny
from mozaik.data.shards import ShardWriter
from mozaik.eval import evaluate_bpb, write_report
from mozaik.eval.blocks import BlockPositionStats, word_block_positions, word_starts
from mozaik.eval.report import block_summary_line
from mozaik.model import MozaikModel
from mozaik.tokenizer import BOS_ID, PAD_ID, encode_document


def _ids(data: bytes) -> torch.Tensor:
    return torch.tensor([list(data)])


def test_word_starts():
    text = "ab cd\nşe  f".encode()
    got = word_starts(_ids(text))[0].tolist()
    expected = [False] * len(text)
    for i in (3, 6, 11):  # c, the lead byte of ş, f (after two spaces)
        expected[i] = True
    assert got == expected
    assert not word_starts(torch.tensor([[0x20, PAD_ID, 0x20, BOS_ID]])).any()
    # A word that opens a word-bounded block follows the space before the pads.
    assert word_starts(torch.tensor([[0x61, 0x20, PAD_ID, PAD_ID, 0x62]]))[0].tolist() == [
        False,
        False,
        False,
        False,
        True,
    ]


def test_stats_by_position_skip_each_documents_first_block():
    rng = np.random.default_rng(0)
    ids = torch.tensor(rng.choice(list(b"abc de "), size=(1, 64)).astype(np.int64))
    ids[0, 0] = BOS_ID
    ids[0, 32] = BOS_ID  # a second document starts at block 2
    nll = (torch.arange(64) % 16 + 1).double().expand(1, 64)
    stats = BlockPositionStats(16)  # fixed 16-byte blocks
    stats.add(ids, nll, ids < 256)
    r = stats.result()
    assert r["all"]["bytes"] == [2] * 16  # blocks 1 and 3 only
    assert stats.word_pos.sum() == stats.count[1].sum()  # the same word starts, moved
    for p in range(16):
        assert r["all"]["bpb"][p] == pytest.approx((p + 1) / math.log(2))
    ws = word_starts(ids)[0].view(4, 16)[[1, 3]].sum(0).tolist()
    assert r["word_start"]["bytes"] == ws
    assert r["word_start_share"] == pytest.approx(sum(ws) / 32)


def test_word_block_positions():
    def run(text: bytes, starts=(), lo=4, slot=6):
        ids = np.frombuffer(text, dtype=np.uint8).astype(np.int64)
        return word_block_positions(ids, np.array(starts, dtype=np.int64), lo, slot).tolist()

    # Closes after the first whitespace once 4 bytes are in, never past 6 bytes.
    assert run(b"ab cd efgh ij") == [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 0, 1]
    assert run(b"abcdefghij") == [0, 1, 2, 3, 4, 5, 0, 1, 2, 3]
    assert run(b"abcdefgh", starts=[0, 4]) == [0, 1, 2, 3, 0, 1, 2, 3]  # documents start blocks


def test_word_mode_stats_report_alignment_and_fill():
    text = "Kelime sınırlı bloklarda blokların çoğu bir kelimenin başında açılır. " * 6
    ids = torch.tensor([encode_document(text)])
    nll = torch.ones(ids.shape, dtype=torch.float64)
    stats = BlockPositionStats()  # the default layout: word-bounded blocks
    stats.add(ids, nll, ids < 256)
    r = stats.result()
    assert r["mode"] == "word" and r["block_size"] == 24 and r["word_blocks"] is None
    assert r["aligned"] > 0.25  # word starts at position 0 (fixed blocks: about 6 %)
    assert 16 <= r["fill"] <= 24
    assert stats.word_pos.sum() == 0  # nothing to replay


def test_gain_estimates():
    stats = BlockPositionStats(16)
    stats.count[:] = 10
    stats.nats[0] = 10 * 1.5  # all bytes: 1.5 nats each -> 240 nats in total
    stats.nats[1] = 10 * 2.0  # word starts: 2 nats ...
    stats.nats[1, 0] = 10 * 1.0  # ... but 1 nat at the block start -> 310 nats
    stats.word_pos[0], stats.word_pos[5] = 40, 120  # the word rule aligns 40 of 160
    wb = stats.result()["word_blocks"]
    assert wb["gain"] == pytest.approx((310 - (40 * 1.0 + 120 * 2.0)) / 240)
    assert wb["gain_upper_bound"] == pytest.approx((310 - 160 * 1.0) / 240)
    assert wb["aligned_fixed"] == pytest.approx(10 / 160)
    assert wb["aligned_word"] == pytest.approx(40 / 160)
    # Positions past the fixed block cost as much as its last position.
    stats.word_pos[5], stats.word_pos[20] = 0, 120
    assert stats.result()["word_blocks"]["gain"] == pytest.approx(wb["gain"])
    empty = BlockPositionStats(16).result()["word_blocks"]
    assert empty["gain"] is None and empty["gain_upper_bound"] is None


@pytest.mark.parametrize("mode", ["word", "fixed"])
def test_evaluate_bpb_reports_block_positions(tmp_path, mode):
    torch.manual_seed(0)
    model = MozaikModel(tiny(mode)).eval()
    size = model.cfg.block_size
    for name in ("a_tr", "b_en"):
        with ShardWriter(tmp_path / "validation" / name) as w:
            for _ in range(3):
                w.write_text("örnek metin burada duruyor ve şöyle devam ediyor " * 5)
    report = {"sources": {"a_tr": {"lang": "tr"}, "b_en": {"lang": "en"}}}
    (tmp_path / "report.json").write_text(json.dumps(report))
    r = evaluate_bpb(model, tmp_path, seq_len=16 * size, batch_size=2, quiet=True)
    blocks = r["blocks"]
    assert set(blocks) == {"tr", "en", "total"}
    total = [a + b for a, b in zip(*(blocks[k]["all"]["bytes"] for k in ("tr", "en")), strict=True)]
    assert blocks["total"]["all"]["bytes"] == total
    assert 0 < sum(total) < r["total"]["bytes"]  # first blocks are left out
    assert blocks["total"]["mode"] == mode and len(total) == size
    wb = blocks["total"]["word_blocks"]
    if mode == "fixed":
        assert wb["gain"] is not None and wb["aligned_word"] > wb["aligned_fixed"]
        assert "tahmini kazancı" in block_summary_line(blocks)
    else:
        assert wb is None and blocks["total"]["aligned"] > 0.25
        assert "blok başında" in block_summary_line(blocks)

    text = write_report(tmp_path / "rapor.md", "mozaik-tiny", "x.pt", r).read_text()
    assert "## Blok içi konum (tanı)" in text and f"| {size - 1} |" in text
    assert "TR kelime başı" in text
    assert ("kelime sınırlı" if mode == "word" else f"sabit {size} bayt") in text

    plain = evaluate_bpb(
        model, tmp_path, seq_len=16 * size, batch_size=2, quiet=True, block_positions=False
    )
    assert "blocks" not in plain and plain["total"] == r["total"]
