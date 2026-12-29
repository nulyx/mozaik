import pytest
import torch

from mozaik.model import MozaikModel, get_config, lm_loss

CFG = get_config("mozaik-tiny")


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return MozaikModel(CFG).eval()


def test_forward_shapes(model):
    ids = torch.randint(0, 256, (2, 64))
    x = model.embed(ids)
    u, blocks = model.encoder(x)
    assert u.shape == (2, 16, CFG.d_unit)
    assert blocks.shape == (2, 4, CFG.d_global)
    h = model.global_model(blocks)
    assert h.shape == blocks.shape
    logits = model(ids)
    assert logits.shape == (2, 64, CFG.vocab_size)
    assert torch.isfinite(logits).all()


def test_rejects_unaligned_length(model):
    with pytest.raises(ValueError):
        model(torch.zeros(1, 20, dtype=torch.long))


def test_rejects_too_long(model):
    with pytest.raises(ValueError):
        model(torch.zeros(1, CFG.max_seq_len + 16, dtype=torch.long))


def test_initial_loss_near_uniform(model):
    ids = torch.randint(0, 256, (2, 64))
    loss, n = lm_loss(model(ids), ids)
    assert n == 128
    assert abs(loss.item() - torch.log(torch.tensor(272.0)).item()) < 0.5


def test_backward_and_gradient_checkpointing_match():
    torch.manual_seed(0)
    ids = torch.randint(0, 256, (2, 64))
    a = MozaikModel(CFG).train()
    b = MozaikModel(CFG).train()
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
    attn = model.global_model.layers[0].attn
    mlp = model.global_model.layers[0].mlp
    assert hasattr(attn, "wqkv") and not hasattr(attn, "wq")
    assert hasattr(mlp, "w_gate_up") and not hasattr(mlp, "w_gate")
    expected_qkv = (CFG.global_heads + 2 * CFG.global_kv_heads) * CFG.head_dim
    assert attn.wqkv.weight.shape == (expected_qkv, CFG.d_global)
    assert mlp.w_gate_up.weight.shape == (2 * CFG.global_mlp, CFG.d_global)
