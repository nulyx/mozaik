"""Hybrid Muon + AdamW optimizer (pure PyTorch, zero external dependencies).

2D hidden weight matrices are updated with Muon (Nesterov momentum orthogonalized via
5-step quintic Newton-Schulz iteration and matched-RMS scaling so the same learning rate
works as AdamW). Embeddings, output heads, 1D norms/biases, and 3D depthwise convolutions
are updated with decoupled AdamW.

Some ``nn.Linear`` layers hold several matrices stacked by rows for speed (fused Q/K/V,
fused SwiGLU gate/up, per-slot decoder projections). Muon orthogonalizes each of those
matrices separately, as if they were separate layers (``fused_row_splits``).
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch
from torch import Tensor, nn
from torch.optim import Optimizer


def zeropower_via_newtonschulz5(g: Tensor, steps: int = 5) -> Tensor:
    """Approximate the orthogonal polar factor of 2D matrix ``g`` via 5-step Newton-Schulz."""
    if g.ndim != 2:
        raise ValueError(f"Newton-Schulz expects a 2D tensor, got shape {tuple(g.shape)}")
    return _polar(g[None], steps)[0]


def _polar(g, steps):
    a, b, c = 3.4445, -4.7750, 2.0315
    use_bf16 = g.is_cuda and torch.cuda.get_device_capability(g.device)[0] >= 8
    x = g.bfloat16() if use_bf16 else g.float()
    transposed = x.shape[-2] > x.shape[-1]
    if transposed:
        x = x.mT
    x = x / (torch.linalg.vector_norm(x, dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        aa = torch.bmm(x, x.mT)
        bb = b * aa + c * torch.bmm(aa, aa)
        x = a * x + torch.bmm(bb, x)
    return x.mT if transposed else x


def fused_row_splits(model: nn.Module) -> dict[Tensor, tuple[int, ...]]:
    """Row splits of fused weight matrices: parameter -> sizes of its stacked matrices."""
    from mozaik.model.decoder import LocalDecoder
    from mozaik.model.layers import Attention, SwiGLU

    splits: dict[Tensor, tuple[int, ...]] = {}
    for module in model.modules():
        if isinstance(module, Attention):
            splits[module.wqkv.weight] = (module.q_dim, module.kv_dim, module.kv_dim)
        elif isinstance(module, SwiGLU):
            hidden = module.w_gate_up.out_features // 2
            splits[module.w_gate_up.weight] = (hidden, hidden)
        elif isinstance(module, LocalDecoder):
            cfg = module.cfg
            splits[module.summary_proj.weight] = (cfg.d_unit,) * cfg.units_per_block
            splits[module.unit_proj.weight] = (cfg.d_byte,) * cfg.unit_size
    return splits


class MuonAdamW(Optimizer):
    """Single optimizer combining Muon (for 2D hidden matrices) and AdamW (for all other params).

    Parameter groups with ``use_muon=True`` use Muon; groups with ``use_muon=False`` use
    decoupled AdamW. Keeping both inside one ``Optimizer`` preserves native compatibility
    with ``GradScaler``, LR schedulers, DDP, and checkpoint ``state_dict`` resume.
    ``row_splits`` maps fused Muon parameters to the row sizes of their stacked matrices.
    """

    def __init__(
        self,
        params: Iterable[dict],
        lr: float = 1e-3,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        row_splits: dict[Tensor, tuple[int, ...]] | None = None,
    ) -> None:
        self.batch_matrices = 4
        self.row_splits = dict(row_splits or {})
        defaults = {
            "lr": lr,
            "weight_decay": weight_decay,
            "momentum": momentum,
            "nesterov": nesterov,
            "ns_steps": ns_steps,
            "betas": betas,
            "eps": eps,
            "use_muon": False,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            if group.get("use_muon", False):
                beta = group["momentum"]
                nesterov = group["nesterov"]
                ns_steps = group["ns_steps"]
                groups = {}
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(p)
                    buf = state["momentum_buffer"]
                    splits = self.row_splits.get(p, (p.shape[0],))
                    for part, g, m in zip(
                        p.split(splits), p.grad.split(splits), buf.split(splits), strict=True
                    ):
                        groups.setdefault((part.device, part.dtype, part.shape), []).append(
                            (part, g, m)
                        )
                for parts in groups.values():
                    # Bound peak work space even for the widest MLP matrices.
                    for i in range(0, len(parts), self.batch_matrices):
                        weights, grads, buffers = zip(
                            *parts[i : i + self.batch_matrices], strict=True
                        )
                        torch._foreach_lerp_(buffers, grads, 1 - beta)
                        updates = torch._foreach_lerp(grads, buffers, beta) if nesterov else buffers
                        scale = 0.2 * math.sqrt(max(weights[0].shape))
                        ortho = _polar(torch.stack(updates), ns_steps).to(weights[0].dtype)
                        if wd:
                            torch._foreach_mul_(weights, 1 - lr * wd)
                        torch._foreach_add_(weights, ortho.unbind(), alpha=-lr * scale)
            else:
                beta1, beta2 = group["betas"]
                eps = group["eps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] += 1
                    t = state["step"]
                    m, v = state["exp_avg"], state["exp_avg_sq"]
                    m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    bc1 = 1.0 - beta1**t
                    bc2 = 1.0 - beta2**t
                    denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
                    if wd:
                        p.mul_(1.0 - lr * wd)
                    p.addcdiv_(m, denom, value=-lr / bc1)
        return loss


def build_muon_adamw(
    model: nn.Module,
    lr: float,
    weight_decay: float = 0.1,
    beta1: float = 0.9,
    beta2: float = 0.95,
    muon_momentum: float = 0.95,
    ns_steps: int = 5,
) -> MuonAdamW:
    """Partition model parameters into Muon (2D hidden matrices) and AdamW (everything else)."""
    muon_params: list[nn.Parameter] = []
    adam_decay: list[nn.Parameter] = []
    adam_no_decay: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_embedding_or_head = "embed" in name or "lm_head" in name or name.endswith("_pos.weight")
        if p.ndim == 2 and not is_embedding_or_head:
            muon_params.append(p)
        elif p.ndim < 2 or is_embedding_or_head:
            adam_no_decay.append(p)
        else:
            # 3D depthwise conv weights get decoupled AdamW weight decay.
            adam_decay.append(p)
    groups = [
        {"params": muon_params, "use_muon": True, "weight_decay": weight_decay},
        {"params": adam_decay, "use_muon": False, "weight_decay": weight_decay},
        {"params": adam_no_decay, "use_muon": False, "weight_decay": 0.0},
    ]
    return MuonAdamW(
        [g for g in groups if g["params"]],
        lr=lr,
        weight_decay=weight_decay,
        momentum=muon_momentum,
        ns_steps=ns_steps,
        betas=(beta1, beta2),
        row_splits=fused_row_splits(model),
    )
