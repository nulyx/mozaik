"""Two-stage local decoder: block summary -> units -> bytes.

Unit ``n`` (k-th unit of block ``j``) receives::

    u_enc[n - 1] + W_summary(summary[j]) + P_unit[k]

where ``summary[j]`` is the global output of block ``j - 1``. Byte ``t`` (i-th byte of
unit ``m``) receives::

    E[byte t - 1] + W_unit(y_unit[m]) + P_byte[i]

Learned start vectors replace the missing "previous" item at the start of a sequence.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from mozaik.model.config import MozaikConfig
from mozaik.model.layers import ConvStack, RMSNorm


class LocalDecoder(nn.Module):
    def __init__(self, cfg: MozaikConfig) -> None:
        super().__init__()
        self.cfg = cfg
        std = cfg.init_std
        self.block_start = nn.Parameter(torch.randn(cfg.d_global) * std)
        self.unit_start = nn.Parameter(torch.randn(cfg.d_unit) * std)
        self.byte_start = nn.Parameter(torch.randn(cfg.d_byte) * std)

        self.summary_proj = nn.Linear(cfg.d_global, cfg.d_unit, bias=False)
        self.unit_pos = nn.Embedding(cfg.units_per_block, cfg.d_unit)
        self.unit_stack = ConvStack(
            cfg.dec_unit_layers, cfg.d_unit, cfg.unit_mlp, cfg.unit_kernel, cfg.norm_eps
        )

        self.unit_proj = nn.Linear(cfg.d_unit, cfg.d_byte, bias=False)
        self.byte_pos = nn.Embedding(cfg.unit_size, cfg.d_byte)
        self.byte_stack = ConvStack(
            cfg.dec_byte_layers, cfg.d_byte, cfg.byte_mlp, cfg.byte_kernel, cfg.norm_eps
        )
        self.norm = RMSNorm(cfg.d_byte, cfg.norm_eps)

    # ---- unit level ----------------------------------------------------------------------

    def unit_inputs(self, prev_units: Tensor, summaries: Tensor, unit_index: Tensor) -> Tensor:
        """``prev_units`` and ``summaries`` are aligned per unit; ``unit_index`` is the absolute unit position."""
        pos = self.unit_pos(unit_index % self.cfg.units_per_block)
        return prev_units + self.summary_proj(summaries) + pos

    def decode_units(
        self, g: Tensor, states: list[Tensor] | None = None
    ) -> tuple[Tensor, list[Tensor]]:
        return self.unit_stack(g, states)

    # ---- byte level ----------------------------------------------------------------------

    def byte_inputs(self, prev_bytes: Tensor, unit_context: Tensor, byte_index: Tensor) -> Tensor:
        pos = self.byte_pos(byte_index % self.cfg.unit_size)
        return prev_bytes + self.unit_proj(unit_context) + pos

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
        cfg = self.cfg
        b, nu, _ = u_enc.shape
        t = byte_emb.shape[1]
        device = u_enc.device

        summaries = torch.cat([self.block_start.expand(b, 1, -1).to(h.dtype), h[:, :-1]], dim=1)
        summaries = summaries.repeat_interleave(cfg.units_per_block, dim=1)
        prev_units = torch.cat(
            [self.unit_start.expand(b, 1, -1).to(u_enc.dtype), u_enc[:, :-1]], dim=1
        )
        g2 = self.unit_inputs(prev_units, summaries, torch.arange(nu, device=device))
        y2, _ = self.decode_units(g2)

        context = y2.repeat_interleave(cfg.unit_size, dim=1)
        prev_bytes = torch.cat(
            [self.byte_start.expand(b, 1, -1).to(byte_emb.dtype), byte_emb[:, :-1]], dim=1
        )
        g1 = self.byte_inputs(prev_bytes, context, torch.arange(t, device=device))
        y1, _ = self.decode_bytes(g1)
        return y1
