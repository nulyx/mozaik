"""Tests for v0.8.31 upgrades: document boundaries, z-loss, untied lm_head, MTP, RoPE 100k + YaRN."""

import pytest
import torch

from block_modes import MODES, check_cached_matches_full, perturbed, text_like, tiny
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


@pytest.mark.parametrize("mode", MODES)
@torch.no_grad()
def test_untied_lm_head_and_cache_equivalence(mode):
    m = perturbed(tiny(mode))
    assert m.lm_head.weight is not m.embed.weight
    assert m.lm_head.weight.shape == (CFG.vocab_size, CFG.d_byte)
    check_cached_matches_full(m, text_like(60, seed=1), prefill_len=19)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("boundary_id", [BOS_ID, SYSTEM_ID])
@torch.no_grad()
def test_document_boundary_mask_isolates_global_blocks(boundary_id, mode):
    m = perturbed(tiny(mode))
    b = m.cfg.block_size
    # Two documents: blocks 0..1 (doc A), blocks 2..3 (doc B).
    ids_a = torch.randint(0, 256, (1, 4 * b))
    ids_a[0, 0] = boundary_id
    ids_a[0, 2 * b] = boundary_id
    ids_b = ids_a.clone()
    ids_b[0, 1 : 2 * b] = torch.randint(0, 256, (2 * b - 1,))

    mask = block_document_mask(ids_a, b)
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


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("boundary_id", [BOS_ID, SYSTEM_ID])
@torch.no_grad()
def test_document_boundary_preserves_causality(boundary_id, mode):
    """A boundary token at ids[:, cut] never affects logits[:, :cut].

    The boundary position itself starts fresh (like position 0 of a new sequence); its
    target is the boundary token, which no loss ever learns.
    """
    m = perturbed(tiny(mode))
    cut = 2 * m.cfg.block_size
    torch.manual_seed(3)
    ids = torch.randint(0, 256, (1, 2 * cut))
    changed = ids.clone()
    changed[0, cut] = boundary_id
    a, b = m(ids), m(changed)
    assert torch.allclose(a[:, :cut], b[:, :cut], atol=1e-5)
    assert torch.allclose(b[:, cut], m(changed[:, cut:])[:, 0], atol=1e-5)
    if boundary_id == BOS_ID:
        assert not default_loss_mask(changed)[0, cut]
    else:
        chat = encode_chat(with_system_prompt([{"role": "user", "content": "x"}]))
        assert chat.ids[0] == SYSTEM_ID and not chat.mask[0]


@torch.no_grad()
def test_single_document_returns_none_mask():
    ids = torch.randint(0, 256, (2, 4 * CFG.block_size))
    ids[:, 0] = BOS_ID
    assert block_document_mask(ids, CFG.block_size) is None


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("which", range(6))
@torch.no_grad()
def test_mtp_strict_causality_and_shapes(which, mode):
    m = perturbed(tiny(mode))
    b = m.cfg.block_size
    n = 4 * b
    cut = [2, b - 1, b, b + 1, 2 * b, 3 * b - 1][which]
    torch.manual_seed(cut)
    ids = torch.randint(0, 256, (1, n))
    changed = ids.clone()
    changed[:, cut:] = (changed[:, cut:] + 1) % 256

    logits_a, mtp_a = m(ids, return_mtp=True)
    logits_b, mtp_b = m(changed, return_mtp=True)
    assert len(mtp_a) == 1
    assert mtp_a[0].shape == (1, n - 1, CFG.vocab_size)
    assert torch.allclose(logits_a[:, : cut + 1], logits_b[:, : cut + 1], atol=1e-5)
    # mtp_a[0][:, t] predicts ids[:, t+1] from ids[:, :t+1]; so t < cut cannot see ids[:, cut].
    assert torch.allclose(mtp_a[0][:, :cut], mtp_b[0][:, :cut], atol=1e-5)
    # At t == cut, MTP receives embed(ids[:, cut]), so it must react to the change.
    assert not torch.allclose(mtp_a[0][:, cut], mtp_b[0][:, cut], atol=1e-5)


def test_training_loss_z_loss_and_mtp_boundary_masking():
    torch.manual_seed(0)
    m = MozaikModel(CFG).train()
    b = CFG.block_size
    ids = torch.randint(0, 256, (2, 2 * b))
    ids[0, b - 2] = EOS_ID
    ids[0, b - 1] = PAD_ID
    ids[0, b] = BOS_ID
    ids[1, b - 1] = END_ID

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


@pytest.mark.parametrize("mode", MODES)
@torch.no_grad()
def test_yarn_rope_scaling_and_extended_context(mode):
    assert CFG.rope_theta == 100_000.0
    std = RotaryEmbedding(head_dim=64, theta=100_000.0, max_len=1024, scale=1.0)
    yarn = RotaryEmbedding(head_dim=64, theta=100_000.0, max_len=2048, scale=2.0, orig_max_len=1024)
    assert std.mscale == 1.0
    assert yarn.mscale > 1.0
    # Lowest frequency (last index) is scaled down by 2x; highest frequency (index 0) is untouched.
    assert torch.isclose(yarn.inv_freq[0], std.inv_freq[0])
    assert torch.isclose(yarn.inv_freq[-1], std.inv_freq[-1] / 2.0)

    b = tiny(mode).block_size
    ext_cfg = tiny(mode, max_seq_len=32 * b, rope_scale=2.0, rope_orig_max_blocks=16)
    m = perturbed(ext_cfg)
    # Past the original 16 blocks, with the cache.
    state, _ = check_cached_matches_full(m, text_like(20 * b, seed=4), prefill_len=17 * b)
    assert state.n_blocks > 16
