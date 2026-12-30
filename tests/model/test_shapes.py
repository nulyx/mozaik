import pytest
import torch

from block_modes import MODES, tiny
from mozaik.model import MozaikModel, lm_loss


@pytest.fixture(scope="module", params=MODES)
def model(request):
    torch.manual_seed(0)
    return MozaikModel(tiny(request.param)).eval()


def test_forward_shapes(model):
    cfg = model.cfg
    ids = torch.randint(0, 256, (2, 4 * cfg.block_size))
    x = model.embed(ids)
    u, blocks = model.encoder(x)
    assert u.shape == (2, cfg.block_size, cfg.d_unit)  # 4 blocks of block_size / 4 units
    assert blocks.shape == (2, 4, cfg.d_global)
    h = model.global_model(blocks)
    assert h.shape == blocks.shape
    logits = model(ids)
    assert logits.shape == (2, 4 * cfg.block_size, cfg.vocab_size)
    assert torch.isfinite(logits).all()


def test_rejects_unaligned_length(model):
    with pytest.raises(ValueError):
        model(torch.zeros(1, 20, dtype=torch.long))


def test_rejects_too_long(model):
    with pytest.raises(ValueError):
        model(torch.zeros(1, model.cfg.max_seq_len + model.cfg.block_size, dtype=torch.long))


def test_initial_loss_near_uniform(model):
    ids = torch.randint(0, 256, (2, 4 * model.cfg.block_size))
    loss, n = lm_loss(model(ids), ids)
    assert n == ids.numel()
    assert abs(loss.item() - torch.log(torch.tensor(272.0)).item()) < 0.5


@pytest.mark.parametrize("mode", MODES)
def test_backward_and_gradient_checkpointing_match(mode):
    cfg = tiny(mode)
    torch.manual_seed(0)
    ids = torch.randint(0, 256, (2, 4 * cfg.block_size))
    a = MozaikModel(cfg).train()
    b = MozaikModel(cfg).train()
    b.load_state_dict(a.state_dict())
    b.set_gradient_checkpointing(True)
    la, _ = lm_loss(a(ids), ids)
    lb, _ = lm_loss(b(ids), ids)
    la.backward()
    lb.backward()
    assert torch.allclose(la, lb)
    ga = a.encoder.byte_stack.blocks[0].mlp.w_gate_up.weight.grad
    gb = b.encoder.byte_stack.blocks[0].mlp.w_gate_up.weight.grad
    assert torch.allclose(ga, gb, atol=1e-6)


def test_fused_projections_present(model):
    cfg = model.cfg
    attn = model.global_model.layers[0].attn
    mlp = model.global_model.layers[0].mlp
    assert hasattr(attn, "wqkv") and not hasattr(attn, "wq")
    assert hasattr(mlp, "w_gate_up") and not hasattr(mlp, "w_gate")
    expected_qkv = (cfg.global_heads + 2 * cfg.global_kv_heads) * cfg.head_dim
    assert attn.wqkv.weight.shape == (expected_qkv, cfg.d_global)
    assert mlp.w_gate_up.weight.shape == (2 * cfg.global_mlp, cfg.d_global)


def test_block_sizes_of_the_two_modes():
    word, fixed = tiny("word"), tiny("fixed")
    assert (word.block_mode, word.block_size, word.units_per_block) == ("word", 24, 6)
    assert (fixed.block_mode, fixed.block_size, fixed.units_per_block) == ("fixed", 16, 4)
    model = MozaikModel(word)
    assert model.encoder.down2.in_features == 6 * word.d_unit
    assert model.decoder.summary_proj.out_features == 6 * word.d_unit
