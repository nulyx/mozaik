"""Two-stage local decoder: block summary -> units -> bytes.

Unit ``n`` (k-th unit of block ``j``) receives::

    u_enc[n - 1] + (W_summary(summary[j]))[k] + P_unit[k]

where ``summary[j]`` is the global output of block ``j - 1``. Byte ``t`` (i-th byte of
unit ``m``) receives::

    E[byte t - 1] + (W_unit(y_unit[m]))[i] + P_byte[i]

Each unit ``k`` and each byte ``i`` gets its own dedicated projection slice (MegaByte-style).
During incremental generation, ``project_summary`` runs once per 16-byte block and
``project_unit`` runs once per 4-byte unit; individual steps just index the cached slice.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from mozaik.model.config import MozaikConfig
from mozaik.model.layers import ConvBlock, ConvStack, RMSNorm


class LocalDecoder(nn.Module):
    def __init__(self, cfg: MozaikConfig) -> None:
        super().__init__()
        self.cfg = cfg
        std = cfg.init_std
        self.block_start = nn.Parameter(torch.randn(cfg.d_global) * std)
        self.unit_start = nn.Parameter(torch.randn(cfg.d_unit) * std)
        self.byte_start = nn.Parameter(torch.randn(cfg.d_byte) * std)

        self.summary_proj = nn.Linear(cfg.d_global, cfg.d_unit * cfg.units_per_block, bias=False)
        self.unit_pos = nn.Embedding(cfg.units_per_block, cfg.d_unit)
        self.unit_stack = ConvStack(
            cfg.dec_unit_layers, cfg.d_unit, cfg.unit_mlp, cfg.unit_kernel, cfg.norm_eps
        )

        self.unit_proj = nn.Linear(cfg.d_unit, cfg.d_byte * cfg.unit_size, bias=False)
        self.byte_pos = nn.Embedding(cfg.unit_size, cfg.d_byte)
        self.byte_stack = ConvStack(
            cfg.dec_byte_layers, cfg.d_byte, cfg.byte_mlp, cfg.byte_kernel, cfg.norm_eps
        )
        self.norm = RMSNorm(cfg.d_byte, cfg.norm_eps)

    # ---- unit level ----------------------------------------------------------------------

    def project_summary(self, summary: Tensor) -> Tensor:
        """Project block summary ``(B, n, d_global)`` -> ``(B, n * units_per_block, d_unit)``."""
        b, n, _ = summary.shape
        return self.summary_proj(summary).reshape(b, n * self.cfg.units_per_block, self.cfg.d_unit)

    def unit_inputs_from_proj(
        self, prev_units: Tensor, summary_proj: Tensor, unit_index: Tensor
    ) -> Tensor:
        """Combine previous unit, pre-projected summary slice and position embedding."""
        pos = self.unit_pos(unit_index % self.cfg.units_per_block)
        return prev_units + summary_proj + pos

    def decode_units(
        self, g: Tensor, states: list[Tensor] | None = None
    ) -> tuple[Tensor, list[Tensor]]:
        return self.unit_stack(g, states)

    # ---- byte level ----------------------------------------------------------------------

    def project_unit(self, unit_ctx: Tensor) -> Tensor:
        """Project unit context ``(B, m, d_unit)`` -> ``(B, m * unit_size, d_byte)``."""
        b, m, _ = unit_ctx.shape
        return self.unit_proj(unit_ctx).reshape(b, m * self.cfg.unit_size, self.cfg.d_byte)

    def byte_inputs_from_proj(
        self, prev_bytes: Tensor, unit_proj: Tensor, byte_index: Tensor
    ) -> Tensor:
        """Combine previous byte, pre-projected unit slice and position embedding."""
        pos = self.byte_pos(byte_index % self.cfg.unit_size)
        return prev_bytes + unit_proj + pos

    def decode_bytes(
        self, g: Tensor, states: list[Tensor] | None = None
    ) -> tuple[Tensor, list[Tensor]]:
        y, s = self.byte_stack(g, states)
        return self.norm(y), s

    # ---- full sequence (training) --------------------------------------------------------

    def forward(self, h: Tensor, u_enc: Tensor, byte_emb: Tensor) -> Tensor:
        """
        Args:
            h: Global outputs (B, nb, d_global).
            u_enc: Encoder unit vectors (B, nu, d_unit), nu = 4 * nb.
            byte_emb: Byte embeddings of the input (B, T, d_byte), T = 4 * nu.
        Returns:
            Normalized byte features (B, T, d_byte); position t predicts byte t.
        """
        b, nu, _ = u_enc.shape
        t = byte_emb.shape[1]
        device = u_enc.device

        summaries = torch.cat([self.block_start.expand(b, 1, -1).to(h.dtype), h[:, :-1]], dim=1)
        prev_units = torch.cat(
            [self.unit_start.expand(b, 1, -1).to(u_enc.dtype), u_enc[:, :-1]], dim=1
        )
        g2 = self.unit_inputs_from_proj(
            prev_units, self.project_summary(summaries), torch.arange(nu, device=device)
        )
        y2, _ = self.decode_units(g2)

        prev_bytes = torch.cat(
            [self.byte_start.expand(b, 1, -1).to(byte_emb.dtype), byte_emb[:, :-1]], dim=1
        )
        g1 = self.byte_inputs_from_proj(
            prev_bytes, self.project_unit(y2), torch.arange(t, device=device)
        )
        y1, _ = self.decode_bytes(g1)
        return y1


class MTPModule(nn.Module):
    """Lightweight sequential multi-byte prediction step (DeepSeek-V3 style).

    Combines normalized decoder features ``h`` at step ``t`` (which depend on ``0..t-1``)
    with the normalized embedding of byte ``t`` and runs one causal ``ConvBlock`` to
    produce features predicting byte ``t + 1`` through the shared ``lm_head``.
    """

    def __init__(self, cfg: MozaikConfig) -> None:
        super().__init__()
        self.norm_h = RMSNorm(cfg.d_byte, cfg.norm_eps)
        self.norm_e = RMSNorm(cfg.d_byte, cfg.norm_eps)
        self.proj = nn.Linear(2 * cfg.d_byte, cfg.d_byte, bias=False)
        self.block = ConvBlock(cfg.d_byte, cfg.byte_mlp, cfg.byte_kernel, cfg.norm_eps)
        self.norm_out = RMSNorm(cfg.d_byte, cfg.norm_eps)

    def forward(self, h: Tensor, emb: Tensor) -> Tensor:
        x = self.proj(torch.cat([self.norm_h(h), self.norm_e(emb)], dim=-1))
        y, _ = self.block(x)
        return self.norm_out(y)
