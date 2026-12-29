"""Two-stage local decoder: block summary -> units -> bytes.

Unit ``n`` (k-th unit of block ``j``) receives::

    u_enc[n - 1] + W_summary_k(summary[j]) + P_unit[k]

where ``summary[j]`` is the global output of block ``j - 1``. Byte ``t`` (i-th byte of
unit ``m``) receives::

    E[byte t - 1] + W_unit_i(y_unit[m]) + P_byte[i]

With ``cfg.split_projections=True`` (default for current configs), each position ``k``/``i``
receives its own dedicated slice from ``W_summary`` / ``W_unit`` (MegaByte-style). With
``split_projections=False`` (kept for loading older checkpoints), one shared projection is
broadcast to all 4 positions. Learned start vectors replace the missing "previous" item at
the start of a sequence.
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

        summary_out = cfg.d_unit * cfg.units_per_block if cfg.split_projections else cfg.d_unit
        self.summary_proj = nn.Linear(cfg.d_global, summary_out, bias=False)
        self.unit_pos = nn.Embedding(cfg.units_per_block, cfg.d_unit)
        self.unit_stack = ConvStack(
            cfg.dec_unit_layers, cfg.d_unit, cfg.unit_mlp, cfg.unit_kernel, cfg.norm_eps
        )

        unit_out = cfg.d_byte * cfg.unit_size if cfg.split_projections else cfg.d_byte
        self.unit_proj = nn.Linear(cfg.d_unit, unit_out, bias=False)
        self.byte_pos = nn.Embedding(cfg.unit_size, cfg.d_byte)
        self.byte_stack = ConvStack(
            cfg.dec_byte_layers, cfg.d_byte, cfg.byte_mlp, cfg.byte_kernel, cfg.norm_eps
        )
        self.norm = RMSNorm(cfg.d_byte, cfg.norm_eps)

    @staticmethod
    def _select_slice(proj: Tensor, slot: Tensor, slots: int, dim: int) -> Tensor:
        """Select per-position slice ``slot`` (0..slots-1) from ``proj`` of shape (B, T, slots*dim)."""
        b, t, _ = proj.shape
        slot_bt = slot.expand(b, t) if slot.ndim == 1 else slot
        idx = slot_bt[:, :, None, None].expand(b, t, 1, dim)
        return proj.view(b, t, slots, dim).gather(2, idx).squeeze(2)

    # ---- unit level ----------------------------------------------------------------------

    def unit_inputs(self, prev_units: Tensor, summaries: Tensor, unit_index: Tensor) -> Tensor:
        """``prev_units`` and ``summaries`` are aligned per unit; ``unit_index`` is the absolute unit position."""
        slot = unit_index % self.cfg.units_per_block
        pos = self.unit_pos(slot)
        proj = self.summary_proj(summaries)
        if self.cfg.split_projections:
            proj = self._select_slice(proj, slot, self.cfg.units_per_block, self.cfg.d_unit)
        return prev_units + proj + pos

    def decode_units(
        self, g: Tensor, states: list[Tensor] | None = None
    ) -> tuple[Tensor, list[Tensor]]:
        return self.unit_stack(g, states)

    # ---- byte level ----------------------------------------------------------------------

    def byte_inputs(self, prev_bytes: Tensor, unit_context: Tensor, byte_index: Tensor) -> Tensor:
        slot = byte_index % self.cfg.unit_size
        pos = self.byte_pos(slot)
        proj = self.unit_proj(unit_context)
        if self.cfg.split_projections:
            proj = self._select_slice(proj, slot, self.cfg.unit_size, self.cfg.d_byte)
        return prev_bytes + proj + pos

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
        summary_proj = self.summary_proj(summaries)
        if cfg.split_projections:
            summary_proj = summary_proj.reshape(b, nu, cfg.d_unit)
        else:
            summary_proj = summary_proj.repeat_interleave(cfg.units_per_block, dim=1)
        prev_units = torch.cat(
            [self.unit_start.expand(b, 1, -1).to(u_enc.dtype), u_enc[:, :-1]], dim=1
        )
        g2 = (
            prev_units
            + summary_proj
            + self.unit_pos(torch.arange(nu, device=device) % cfg.units_per_block)
        )
        y2, _ = self.decode_units(g2)

        unit_proj = self.unit_proj(y2)
        if cfg.split_projections:
            unit_proj = unit_proj.reshape(b, t, cfg.d_byte)
        else:
            unit_proj = unit_proj.repeat_interleave(cfg.unit_size, dim=1)
        prev_bytes = torch.cat(
            [self.byte_start.expand(b, 1, -1).to(byte_emb.dtype), byte_emb[:, :-1]], dim=1
        )
        g1 = prev_bytes + unit_proj + self.byte_pos(torch.arange(t, device=device) % cfg.unit_size)
        y1, _ = self.decode_bytes(g1)
        return y1
