"""Building blocks: RMSNorm, SwiGLU, causal depthwise convolution, RoPE, attention.

Convolution blocks take and return a *state* (the last ``kernel - 1`` inputs of each
convolution). With ``state=None`` they behave like zero left padding, which is what
training uses; during generation the state carries the recent history so that a single
new position can be processed. The same code path serves both cases.

Packed training sequences hold several documents. With :class:`Boundaries` a convolution
starts every document with zero history, exactly like generation does for a fresh prompt.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

_HAS_RMS_NORM = hasattr(F, "rms_norm")


def _supports_sdpa_gqa() -> bool:
    try:
        q = torch.empty(1, 2, 1, 2)
        k = torch.empty(1, 1, 1, 2)
        F.scaled_dot_product_attention(q, k, k, enable_gqa=True)
        return True
    except TypeError:
        return False


_HAS_SDPA_GQA = _supports_sdpa_gqa()


class RMSNorm(nn.Module):
    """Root-mean-square normalization, always computed in float32."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        xf = x.float()
        if _HAS_RMS_NORM:
            return F.rms_norm(xf, (self.dim,), self.weight.float(), self.eps).type_as(x)
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * self.weight.float()).type_as(x)


class SwiGLU(nn.Module):
    """SwiGLU MLP with fused gate+up projection."""

    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(dim, 2 * hidden, bias=False)
        self.w_down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)


class Boundaries(NamedTuple):
    """Where packed documents start on one sequence level.

    ``starts[b, j]`` is True when position ``j * period`` begins a new document (never for
    ``j == 0``). Documents only start on block boundaries, so ``period`` is the block length
    at that level: 24 positions or 6 units (word-bounded blocks), 16 bytes or 4 units (fixed).
    """

    starts: Tensor  # (B, n) bool
    period: int

    def positions(self, length: int) -> Tensor:
        """(B, length) bool: True at the first position of every new document."""
        b, n = self.starts.shape
        out = torch.zeros(b, n * self.period, dtype=torch.bool, device=self.starts.device)
        out[:, :: self.period] = self.starts
        return out[:, :length]


class CausalDWConv(nn.Module):
    """Depthwise causal 1D convolution over ``(batch, time, dim)`` inputs."""

    def __init__(self, dim: int, kernel: int) -> None:
        super().__init__()
        self.kernel = kernel
        self.weight = nn.Parameter(torch.empty(dim, 1, kernel))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(
        self, x: Tensor, state: Tensor | None = None, bounds: Boundaries | None = None
    ) -> tuple[Tensor, Tensor]:
        d = x.shape[2]
        k = self.kernel
        if state is None:
            xs = F.pad(x.transpose(1, 2), (k - 1, 0))  # (B, D, k-1+T)
            y = F.conv1d(xs, self.weight, self.bias, groups=d).transpose(1, 2)
            if bounds is not None:
                y = y - self._leak(x, bounds).to(y.dtype)
            tail = xs[:, :, xs.shape[2] - (k - 1) :].transpose(1, 2).contiguous()
            return y, tail
        if bounds is not None:
            raise ValueError("document boundaries are only supported without a state")
        xs = torch.cat([state, x], dim=1)  # (B, k-1+T, D)
        y = F.conv1d(xs.transpose(1, 2), self.weight, self.bias, groups=d).transpose(1, 2)
        return y, xs[:, xs.shape[1] - (k - 1) :]

    def _leak(self, x: Tensor, bounds: Boundaries) -> Tensor:
        """What the first ``kernel - 1`` positions of each new document read from the
        previous one; subtracting it starts every document with zero history.

        Only those positions are computed: (kernel - 1)^2 / 2 multiply-adds per block
        boundary, no full-length convolution and no host synchronization.
        """
        k, p = self.kernel, bounds.period
        n = k - 1
        if n > p:
            raise ValueError("the kernel reaches past the previous block (kernel - 1 > period)")
        b, t, d = x.shape
        nb = -(-t // p)
        xb = F.pad(x, (0, 0, 0, nb * p - t)).reshape(b, nb, p, d)
        tail = xb[:, :-1, p - n :]  # last n positions before every block boundary
        w = self.weight[:, 0].to(x.dtype)  # (D, k); tap i reads position t - (k - 1) + i
        rows = []
        for i in range(n):  # position i of the new block reads lags i+1..k-1 across the boundary
            terms = [w[:, k - 1 - lag] * tail[:, :, n + i - lag] for lag in range(i + 1, k)]
            rows.append(torch.stack(terms).sum(0))
        starts = bounds.starts[:, 1:nb, None, None].to(x.dtype)
        leak = torch.stack(rows, dim=2) * starts  # (B, nb-1, n, D)
        leak = F.pad(leak, (0, 0, 0, p - n, 1, 0))  # (B, nb, p, D)
        return leak.reshape(b, nb * p, d)[:, :t]


class ConvBlock(nn.Module):
    """``x + conv(norm(x))`` followed by ``x + mlp(norm(x))`` (ConvNeXt-like)."""

    def __init__(self, dim: int, hidden: int, kernel: int, eps: float) -> None:
        super().__init__()
        self.norm1 = RMSNorm(dim, eps)
        self.conv = CausalDWConv(dim, kernel)
        self.norm2 = RMSNorm(dim, eps)
        self.mlp = SwiGLU(dim, hidden)

    def forward(
        self, x: Tensor, state: Tensor | None = None, bounds: Boundaries | None = None
    ) -> tuple[Tensor, Tensor]:
        h, new_state = self.conv(self.norm1(x), state, bounds)
        x = x + h
        x = x + self.mlp(self.norm2(x))
        return x, new_state


class ConvStack(nn.Module):
    def __init__(self, layers: int, dim: int, hidden: int, kernel: int, eps: float) -> None:
        super().__init__()
        self.kernel = kernel
        self.blocks = nn.ModuleList(ConvBlock(dim, hidden, kernel, eps) for _ in range(layers))
        self.gradient_checkpointing = False

    def forward(
        self, x: Tensor, states: list[Tensor] | None = None, bounds: Boundaries | None = None
    ) -> tuple[Tensor, list[Tensor]]:
        """``bounds``: where packed documents start (training); each starts from scratch."""
        if bounds is not None and states is not None:
            raise ValueError("document boundaries are only supported without states")
        new_states = []
        for i, block in enumerate(self.blocks):
            state = None if states is None else states[i]
            if self.gradient_checkpointing and self.training and state is None:
                x, s = checkpoint(block, x, None, bounds, use_reentrant=False)
            else:
                x, s = block(x, state, bounds)
            new_states.append(s)
        return x, new_states


class RotaryEmbedding(nn.Module):
    """Precomputed rotary position tables with optional YaRN context-extension scaling."""

    def __init__(
        self,
        head_dim: int,
        theta: float,
        max_len: int = 1024,
        scale: float = 1.0,
        orig_max_len: int | None = None,
        beta_fast: float = 32.0,
        beta_slow: float = 1.0,
    ) -> None:
        super().__init__()
        self.scale = float(scale)
        inv_freq_extrap = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        if self.scale > 1.0:
            orig = orig_max_len or max(1, int(round(max_len / self.scale)))
            half = head_dim // 2
            low = max(
                math.floor(
                    head_dim * math.log(orig / (beta_fast * 2 * math.pi)) / (2 * math.log(theta))
                ),
                0,
            )
            high = min(
                math.ceil(
                    head_dim * math.log(orig / (beta_slow * 2 * math.pi)) / (2 * math.log(theta))
                ),
                half - 1,
            )
            ramp = ((torch.arange(half, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(
                0.0, 1.0
            )
            extrap_factor = 1.0 - ramp
            inv_freq = (inv_freq_extrap / self.scale) * (
                1.0 - extrap_factor
            ) + inv_freq_extrap * extrap_factor
            self.mscale = 0.1 * math.log(self.scale) + 1.0
        else:
            inv_freq = inv_freq_extrap
            self.mscale = 1.0
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        cos, sin = self._compute(max(max_len, 1), inv_freq, self.mscale)
        self.register_buffer("cos_cached", cos, persistent=False)
        self.register_buffer("sin_cached", sin, persistent=False)

    @staticmethod
    def _compute(length: int, inv_freq: Tensor, mscale: float = 1.0) -> tuple[Tensor, Tensor]:
        pos = torch.arange(length, device=inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        if mscale != 1.0:
            return freqs.cos() * mscale, freqs.sin() * mscale
        return freqs.cos(), freqs.sin()

    def _ensure_cache(self, end: int, device: torch.device) -> None:
        if self.inv_freq.device != device:
            self.inv_freq = self.inv_freq.to(device)
        if end > self.cos_cached.shape[0] or self.cos_cached.device != device:
            new_len = max(end, self.cos_cached.shape[0])
            cos, sin = self._compute(new_len, self.inv_freq, self.mscale)
            self.cos_cached = cos
            self.sin_cached = sin

    def forward(
        self, start: int | Tensor, length: int, device: torch.device
    ) -> tuple[Tensor, Tensor]:
        if isinstance(start, Tensor):
            if start.numel() == 0:
                empty = torch.empty(
                    (0, 1, length, self.inv_freq.shape[0]), device=device, dtype=torch.float32
                )
                return empty, empty
            end = int(start.max().item()) + length
            self._ensure_cache(end, device)
            pos = (
                start.to(device=device, dtype=torch.long)[:, None]
                + torch.arange(length, device=device, dtype=torch.long)[None, :]
            )
            return self.cos_cached[pos][:, None], self.sin_cached[pos][:, None]
        self._ensure_cache(start + length, device)
        return self.cos_cached[start : start + length], self.sin_cached[start : start + length]


def apply_rotary(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate pairs of the last dimension. ``x``: (B, H, T, D); ``cos``/``sin``: (T, D/2)."""
    x1, x2 = x.float().chunk(2, dim=-1)
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.type_as(x)


class KVCache:
    """Pre-allocated key/value cache for one attention layer."""

    def __init__(
        self,
        batch: int,
        kv_heads: int,
        max_len: int,
        head_dim: int,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        shape = (batch, kv_heads, max_len, head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.length = 0
        self.lengths = torch.zeros(batch, device=device, dtype=torch.long)

    def update(self, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        t = k.shape[2]
        if self.length + t > self.k.shape[2]:
            raise RuntimeError("KV cache is full; the context window was exceeded")
        self.k[:, :, self.length : self.length + t] = k
        self.v[:, :, self.length : self.length + t] = v
        self.length += t
        self.lengths.fill_(self.length)
        return self.k[:, :, : self.length], self.v[:, :, : self.length]

    def update_indices(
        self, indices: Tensor, k: Tensor, v: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Append 1 step per selected batch element and return ``(k, v, attn_mask)``."""
        if k.shape[2] != 1:
            raise ValueError("update_indices expects a single block step (t == 1)")
        pos = self.lengths[indices]
        if (pos >= self.k.shape[2]).any():
            raise RuntimeError("KV cache is full; the context window was exceeded")
        self.k[indices, :, pos] = k[:, :, 0]
        self.v[indices, :, pos] = v[:, :, 0]
        self.lengths[indices] = pos + 1
        max_l = int(self.lengths[indices].max().item())
        self.length = max(self.length, max_l)
        mask = torch.arange(max_l, device=k.device)[None, :] < self.lengths[indices][:, None]
        return self.k[indices, :, :max_l], self.v[indices, :, :max_l], mask[:, None, None, :]


class Attention(nn.Module):
    """Grouped-query attention with fused QKV projection, QK-norm, RoPE and native SDPA GQA."""

    def __init__(self, dim: int, heads: int, kv_heads: int, eps: float) -> None:
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = dim // heads
        self.q_dim = heads * self.head_dim
        self.kv_dim = kv_heads * self.head_dim
        self.wqkv = nn.Linear(dim, self.q_dim + 2 * self.kv_dim, bias=False)
        self.wo = nn.Linear(self.q_dim, dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps)
        self.k_norm = RMSNorm(self.head_dim, eps)

    def forward(
        self,
        x: Tensor,
        rope: tuple[Tensor, Tensor],
        cache: KVCache | None = None,
        cache_indices: Tensor | None = None,
        attn_mask: Tensor | None = None,
    ) -> Tensor:
        b, t, _ = x.shape
        q, k, v = self.wqkv(x).split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
        q = q.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        q, k = self.q_norm(q), self.k_norm(k)
        cos, sin = rope
        q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
        past = 0
        if cache is not None:
            if cache_indices is not None:
                k, v, attn_mask = cache.update_indices(cache_indices, k, v)
            else:
                past = cache.length
                k, v = cache.update(k, v)
        rep = self.heads // self.kv_heads
        gqa_kw: dict[str, bool] = {}
        if rep > 1:
            if _HAS_SDPA_GQA:
                gqa_kw["enable_gqa"] = True
            else:
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
        if attn_mask is not None:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, **gqa_kw)
        elif past == 0:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=t > 1, **gqa_kw)
        else:
            # Queries at positions past..past+t-1 may attend to keys 0..past+i.
            total = k.shape[2]
            qpos = torch.arange(past, past + t, device=x.device)[:, None]
            mask = torch.arange(total, device=x.device)[None, :] <= qpos
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, **gqa_kw)
        return self.wo(out.transpose(1, 2).reshape(b, t, -1))


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int, kv_heads: int, hidden: int, eps: float) -> None:
        super().__init__()
        self.norm1 = RMSNorm(dim, eps)
        self.attn = Attention(dim, heads, kv_heads, eps)
        self.norm2 = RMSNorm(dim, eps)
        self.mlp = SwiGLU(dim, hidden)

    def forward(
        self,
        x: Tensor,
        rope: tuple[Tensor, Tensor],
        cache: KVCache | None = None,
        cache_indices: Tensor | None = None,
        attn_mask: Tensor | None = None,
    ) -> Tensor:
        x = x + self.attn(self.norm1(x), rope, cache, cache_indices, attn_mask)
        return x + self.mlp(self.norm2(x))


def init_weights(module: nn.Module, std: float, residual_layers: int) -> None:
    """Normal init; residual output projections are scaled by ``1/sqrt(2 * layers)``."""
    out_std = std / math.sqrt(2 * max(residual_layers, 1))
    for name, p in module.named_parameters():
        if p.dim() < 2:
            continue
        if name.endswith(("w_down.weight", "wo.weight", "conv.weight")):
            nn.init.normal_(p, mean=0.0, std=out_std)
        else:
            nn.init.normal_(p, mean=0.0, std=std)
