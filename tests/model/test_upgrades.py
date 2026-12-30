"""Tests for v0.8.31 upgrades: document boundaries, z-loss, untied lm_head, MTP, RoPE 100k + YaRN."""

import pytest
import torch

from mozaik.inference import Generator
from mozaik.model import (
    MozaikModel,
    block_document_mask,
    default_loss_mask,
    get_config,
    lm_loss,
    training_loss,
)
from mozaik.model.layers import RotaryEmbedding
from mozaik.tokenizer.chat_template import encode_chat, with_system_prompt
from mozaik.tokenizer.constants import BOS_ID, END_ID, EOS_ID, PAD_ID, SYSTEM_ID

CFG = get_config("mozaik-tiny")


def _perturbed_model(cfg=CFG) -> MozaikModel:
    torch.manual_seed(0)
    m = MozaikModel(cfg).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    return m


@torch.no_grad()
def test_untied_lm_head_and_cache_equivalence():
    m = _perturbed_model()
    assert m.lm_head.weight is not m.embed.weight
    assert m.lm_head.weight.shape == (CFG.vocab_size, CFG.d_byte)

    ids = torch.randint(0, 256, (1, 48))
    full = m(ids)[0]
    gen = Generator(m)
    state = gen.new_state()
    gen.prefill(state, ids[0, :19].tolist())
    for t in range(19, 48):
        assert torch.allclose(gen.next_logits(state), full[t], atol=1e-4)
        gen.feed(state, int(ids[0, t]))


@pytest.mark.parametrize("boundary_id", [BOS_ID, SYSTEM_ID])
@torch.no_grad()
def test_document_boundary_mask_isolates_global_blocks(boundary_id):
    m = _perturbed_model()
    # Two documents: blocks 0..1 (doc A), blocks 2..3 (doc B).
    ids_a = torch.randint(0, 256, (1, 64))
    ids_a[0, 0] = boundary_id
    ids_a[0, 32] = boundary_id
    ids_b = ids_a.clone()
    ids_b[0, 1:32] = torch.randint(0, 256, (31,))

    mask = block_document_mask(ids_a, CFG.block_size)
    assert mask is not None and mask.shape == (1, 1, 4, 4)
    # Block 2 & 3 (doc B) must not attend to block 0 or 1 (doc A).
    assert not mask[0, 0, 2, :2].any()
    assert not mask[0, 0, 3, :2].any()
    assert mask[0, 0, 3, 2] and mask[0, 0, 3, 3]

    # GlobalTransformer output for doc B's blocks (2, 3) is unaffected by doc A's blocks.
    _, blk_a = m.encoder(m.embed(ids_a))
    _, blk_b = m.encoder(m.embed(ids_b))
    # Keep block 2..3 encoder inputs identical to isolate GlobalTransformer attention.
    blk_b[:, 2:] = blk_a[:, 2:]
    h_a = m.global_model(blk_a, attn_mask=mask)
    h_b = m.global_model(blk_b, attn_mask=mask)
    assert torch.allclose(h_a[:, 2:], h_b[:, 2:], atol=1e-5)


@pytest.mark.parametrize("boundary_id", [BOS_ID, SYSTEM_ID])
@torch.no_grad()
def test_document_boundary_preserves_causality(boundary_id):
    """A boundary token at ids[:, cut] never affects logits[:, :cut].

    The boundary position itself starts fresh (like position 0 of a new sequence); its
    target is the boundary token, which no loss ever learns.
    """
    m = _perturbed_model()
    torch.manual_seed(3)
    ids = torch.randint(0, 256, (1, 64))
    changed = ids.clone()
    changed[0, 32] = boundary_id
    a, b = m(ids), m(changed)
    assert torch.allclose(a[:, :32], b[:, :32], atol=1e-5)
    assert torch.allclose(b[:, 32], m(changed[:, 32:])[:, 0], atol=1e-5)
    if boundary_id == BOS_ID:
        assert not default_loss_mask(changed)[0, 32]
    else:
        chat = encode_chat(with_system_prompt([{"role": "user", "content": "x"}]))
        assert chat.ids[0] == SYSTEM_ID and not chat.mask[0]


@torch.no_grad()
def test_single_document_returns_none_mask():
    ids = torch.randint(0, 256, (2, 64))
    ids[:, 0] = BOS_ID
    assert block_document_mask(ids, CFG.block_size) is None


@pytest.mark.parametrize("cut", [2, 15, 16, 17, 32, 47])
@torch.no_grad()
def test_mtp_strict_causality_and_shapes(cut):
    m = _perturbed_model()
    torch.manual_seed(cut)
    ids = torch.randint(0, 256, (1, 64))
    changed = ids.clone()
    changed[:, cut:] = (changed[:, cut:] + 1) % 256

    logits_a, mtp_a = m(ids, return_mtp=True)
    logits_b, mtp_b = m(changed, return_mtp=True)
    assert len(mtp_a) == 1
    assert mtp_a[0].shape == (1, 63, CFG.vocab_size)
    assert torch.allclose(logits_a[:, : cut + 1], logits_b[:, : cut + 1], atol=1e-5)
    # mtp_a[0][:, t] predicts ids[:, t+1] from ids[:, :t+1]; so t < cut cannot see ids[:, cut].
    assert torch.allclose(mtp_a[0][:, :cut], mtp_b[0][:, :cut], atol=1e-5)
    # At t == cut, MTP receives embed(ids[:, cut]), so it must react to the change.
    assert not torch.allclose(mtp_a[0][:, cut], mtp_b[0][:, cut], atol=1e-5)


def test_training_loss_z_loss_and_mtp_boundary_masking():
    torch.manual_seed(0)
    m = MozaikModel(CFG).train()
    ids = torch.randint(0, 256, (2, 32))
    ids[0, 14] = EOS_ID
    ids[0, 15] = PAD_ID
    ids[0, 16] = BOS_ID
    ids[1, 15] = END_ID

    logits, mtp_logits = m(ids, return_mtp=True)
    ref_ce, ref_n = lm_loss(logits, ids)
    tot_base, ce_base, n_base = training_loss(logits, ids)
    assert torch.allclose(tot_base, ref_ce)
    assert torch.allclose(ce_base, ref_ce)
    assert torch.equal(n_base, ref_n)

    tot_z, ce_z, _ = training_loss(logits, ids, z_loss_weight=1e-3)
    assert torch.allclose(ce_z, ref_ce)
    assert tot_z.item() > ref_ce.item()

    tot_mtp, ce_mtp, _ = training_loss(
        logits, ids, z_loss_weight=1e-4, mtp_logits=mtp_logits, mtp_weight=0.1
    )
    assert torch.allclose(ce_mtp, ref_ce)
    assert tot_mtp.item() > tot_z.item() - 0.1
    tot_mtp.backward()
    assert m.mtp[0].proj.weight.grad is not None
    assert m.lm_head.weight.grad is not None

    # mtp_depth=0 cleanly disables MTP.
    no_mtp = MozaikModel(get_config("mozaik-tiny", mtp_depth=0))
    _, empty_mtp = no_mtp(ids, return_mtp=True)
    assert empty_mtp == []


@torch.no_grad()
def test_yarn_rope_scaling_and_extended_context():
    assert CFG.rope_theta == 100_000.0
    std = RotaryEmbedding(head_dim=64, theta=100_000.0, max_len=1024, scale=1.0)
    yarn = RotaryEmbedding(head_dim=64, theta=100_000.0, max_len=2048, scale=2.0, orig_max_len=1024)
    assert std.mscale == 1.0
    assert yarn.mscale > 1.0
    # Lowest frequency (last index) is scaled down by 2x; highest frequency (index 0) is untouched.
    assert torch.isclose(yarn.inv_freq[0], std.inv_freq[0])
    assert torch.isclose(yarn.inv_freq[-1], std.inv_freq[-1] / 2.0)

    ext_cfg = get_config("mozaik-tiny", max_seq_len=512, rope_scale=2.0, rope_orig_max_blocks=16)
    m = _perturbed_model(ext_cfg)
    ids = torch.randint(0, 256, (1, 320))
    full = m(ids)[0]
    gen = Generator(m)
    state = gen.new_state()
    gen.prefill(state, ids[0, :280].tolist())
    for t in range(280, 320):
        assert torch.allclose(gen.next_logits(state), full[t], atol=1e-4)
        gen.feed(state, int(ids[0, t]))
