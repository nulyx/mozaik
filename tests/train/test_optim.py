"""Tests for the hybrid Muon + AdamW optimizer and training integration."""

import torch

from mozaik.model import MozaikModel, get_config
from mozaik.train.checkpoint import load_checkpoint, save_checkpoint
from mozaik.train.optim import (
    MuonAdamW,
    build_muon_adamw,
    fused_row_splits,
    zeropower_via_newtonschulz5,
)
from mozaik.train.trainer import Trainer, default_config

from .test_trainer import _toy_corpus


def test_newtonschulz5_orthogonalizes_wide_and_tall_matrices():
    torch.manual_seed(0)
    for shape in ((16, 32), (32, 16), (24, 24)):
        g = torch.randn(shape)
        u = zeropower_via_newtonschulz5(g, steps=5)
        assert u.shape == shape
        assert torch.isfinite(u).all()
        # Preserves descent direction and equalizes singular values into Keller Jordan's ~[0.6, 1.2] band.
        assert (u * g).sum().item() > 0
        sv = torch.linalg.svdvals(u)
        assert sv.max().item() < 1.3
        assert sv.median().item() > 0.6
        # Far closer to orthogonal than the input matrix.
        gram = u @ u.T if shape[0] <= shape[1] else u.T @ u
        off_diag = (gram - torch.diag(gram.diagonal())).abs().mean().item()
        assert off_diag < 0.1


def test_build_muon_adamw_partitions_parameters_cleanly():
    m = MozaikModel(get_config("mozaik-tiny"))
    opt = build_muon_adamw(m, lr=1e-3, weight_decay=0.1)
    assert isinstance(opt, MuonAdamW)

    muon_ids = {id(p) for g in opt.param_groups if g["use_muon"] for p in g["params"]}
    adam_ids = {id(p) for g in opt.param_groups if not g["use_muon"] for p in g["params"]}
    assert muon_ids.isdisjoint(adam_ids)
    assert len(muon_ids) + len(adam_ids) == sum(1 for _ in m.parameters())

    # 2D hidden weights go to Muon; embed, lm_head, 1D norms, 3D conv go to AdamW.
    assert id(m.global_model.layers[0].attn.wqkv.weight) in muon_ids
    assert id(m.global_model.layers[0].mlp.w_gate_up.weight) in muon_ids
    assert id(m.embed.weight) in adam_ids
    assert id(m.lm_head.weight) in adam_ids
    assert id(m.encoder.byte_stack.blocks[0].conv.weight) in adam_ids
    assert id(m.global_model.norm.weight) in adam_ids


def test_muon_training_and_checkpoint_resume(tmp_path):
    (tmp_path / "data").mkdir()
    _toy_corpus(tmp_path / "data")

    # Save/load optimizer state_dict roundtrip.
    torch.manual_seed(0)
    m = MozaikModel(get_config("mozaik-tiny"))
    opt = build_muon_adamw(m, lr=1e-3)
    m(torch.randint(0, 256, (1, 32))).sum().backward()
    opt.step()
    save_checkpoint(tmp_path / "opt.pt", m, opt, step=1)
    m2 = MozaikModel(get_config("mozaik-tiny"))
    opt2 = build_muon_adamw(m2, lr=1e-3)
    load_checkpoint(tmp_path / "opt.pt", m2, opt2)
    assert len(opt2.state_dict()["state"]) == len(opt.state_dict()["state"])

    # End-to-end training with Muon lowers loss cleanly.
    cfg = default_config(
        "base",
        "mozaik-tiny",
        data=str(tmp_path / "data"),
        out=str(tmp_path / "ckpt_muon"),
        steps=10,
        seq_len=128,
        micro_batch=2,
        grad_accum=1,
        lr=3e-3,
        warmup=2,
        optimizer="muon",
        device="cpu",
        sample_every=0,
        eval_every=0,
        quiet=True,
    )
    res = Trainer(cfg).train()
    assert res["history"][-1] < res["history"][0]

    # Freezes MTP cleanly when mtp_weight == 0.0 (as in SFT).
    cfg_no_mtp = default_config(
        "base",
        "mozaik-tiny",
        data=str(tmp_path / "data"),
        out=str(tmp_path / "ckpt_nomtp"),
        steps=2,
        seq_len=128,
        micro_batch=2,
        grad_accum=1,
        lr=3e-3,
        warmup=1,
        optimizer="adamw",
        mtp_weight=0.0,
        device="cpu",
        sample_every=0,
        eval_every=0,
        quiet=True,
    )
    trainer = Trainer(cfg_no_mtp)
    assert all(not p.requires_grad for p in trainer.model.mtp.parameters())
    trainer.train()


def test_muon_treats_fused_matrices_as_separate_layers():
    """A fused (stacked) weight gets the same update as its parts would get on their own."""
    torch.manual_seed(0)
    parts = [torch.randn(rows, 8) for rows in (8, 4, 4)]
    grads = [torch.randn_like(w) for w in parts]
    separate = [torch.nn.Parameter(w.clone()) for w in parts]
    fused = torch.nn.Parameter(torch.cat(parts))
    for p, g in zip(separate, grads, strict=True):
        p.grad = g.clone()
    fused.grad = torch.cat(grads)
    opt_sep = MuonAdamW([{"params": separate, "use_muon": True}], lr=0.1, weight_decay=0.0)
    opt_fused = MuonAdamW(
        [{"params": [fused], "use_muon": True}],
        lr=0.1,
        weight_decay=0.0,
        row_splits={fused: (8, 4, 4)},
    )
    for _ in range(2):
        opt_sep.step()
        opt_fused.step()
    assert torch.allclose(fused.detach(), torch.cat([p.detach() for p in separate]), atol=1e-6)


def test_fused_row_splits_cover_every_fused_layer():
    m = MozaikModel(get_config("mozaik-tiny"))
    splits = fused_row_splits(m)
    attn = m.global_model.layers[0].attn
    assert splits[attn.wqkv.weight] == (attn.q_dim, attn.kv_dim, attn.kv_dim)
    assert m.decoder.summary_proj.weight in splits and m.decoder.unit_proj.weight in splits
    swiglu = [mod for mod in m.modules() if mod.__class__.__name__ == "SwiGLU"]
    assert all(mod.w_gate_up.weight in splits for mod in swiglu)
    for weight, rows in splits.items():
        assert sum(rows) == weight.shape[0]
    assert build_muon_adamw(m, lr=1e-3).row_splits.keys() == splits.keys()
