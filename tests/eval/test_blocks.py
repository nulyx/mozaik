"""BPB by position inside the block (mozaik.eval.blocks)."""

import json
import math

import numpy as np
import pytest
import torch

from mozaik.data.shards import ShardWriter
from mozaik.eval import evaluate_bpb, write_report
from mozaik.eval.blocks import BlockPositionStats, word_starts
from mozaik.model import MozaikModel, get_config
from mozaik.tokenizer import BOS_ID, PAD_ID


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


def test_stats_by_position_skip_each_documents_first_block():
    rng = np.random.default_rng(0)
    ids = torch.tensor(rng.choice(list(b"abc de "), size=(1, 64)).astype(np.int64))
    ids[0, 0] = BOS_ID
    ids[0, 32] = BOS_ID  # a second document starts at block 2
    nll = (torch.arange(64) % 16 + 1).double().expand(1, 64)
    stats = BlockPositionStats()
    stats.add(ids, nll, ids < 256)
    r = stats.result()
    assert r["all"]["bytes"] == [2] * 16  # blocks 1 and 3 only
    for p in range(16):
        assert r["all"]["bpb"][p] == pytest.approx((p + 1) / math.log(2))
    ws = word_starts(ids)[0].view(4, 16)[[1, 3]].sum(0).tolist()
    assert r["word_start"]["bytes"] == ws
    assert r["word_start_share"] == pytest.approx(sum(ws) / 32)


def test_gain_estimates():
    stats = BlockPositionStats()
    stats.count[:] = 10
    stats.nats[0] = 10 * 1.5  # all bytes: 1.5 nats each
    stats.nats[1] = 10 * 2.0  # word starts: 2 nats ...
    stats.nats[1, 0] = 10 * 1.0  # ... but 1 nat at the block start
    r = stats.result()
    total = stats.nats[0].sum()
    assert r["gain_at_block_start"] == pytest.approx((stats.nats[1].sum() - 160 * 1.0) / total)
    assert r["gain_in_first_unit"] == pytest.approx((stats.nats[1].sum() - 160 * 1.75) / total)
    assert BlockPositionStats().result()["gain_at_block_start"] is None


def test_evaluate_bpb_reports_block_positions(tmp_path):
    torch.manual_seed(0)
    model = MozaikModel(get_config("mozaik-tiny")).eval()
    for name in ("a_tr", "b_en"):
        with ShardWriter(tmp_path / "validation" / name) as w:
            for _ in range(3):
                w.write_text("örnek metin burada duruyor ve şöyle devam ediyor " * 5)
    report = {"sources": {"a_tr": {"lang": "tr"}, "b_en": {"lang": "en"}}}
    (tmp_path / "report.json").write_text(json.dumps(report))
    r = evaluate_bpb(model, tmp_path, seq_len=256, batch_size=2, quiet=True)
    blocks = r["blocks"]
    assert set(blocks) == {"tr", "en", "total"}
    total = [a + b for a, b in zip(*(blocks[k]["all"]["bytes"] for k in ("tr", "en")), strict=True)]
    assert blocks["total"]["all"]["bytes"] == total
    assert 0 < sum(total) < r["total"]["bytes"]  # first blocks are left out
    assert blocks["total"]["gain_in_first_unit"] is not None

    text = write_report(tmp_path / "rapor.md", "mozaik-tiny", "x.pt", r).read_text()
    assert "## Blok içi konum (tanı)" in text and "| 15 |" in text and "TR kelime başı" in text

    plain = evaluate_bpb(
        model, tmp_path, seq_len=256, batch_size=2, quiet=True, block_positions=False
    )
    assert "blocks" not in plain and plain["total"] == r["total"]
