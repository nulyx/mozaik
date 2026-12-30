"""Two-stage local decoder: block summary -> units -> bytes.

Unit ``n`` (k-th unit of block ``j``) receives::

    u_enc[n - 1] + (W_summary(summary[j]))[k] + P_unit[k]

where ``summary[j]`` is the global output of block ``j - 1``. Byte ``t`` (i-th byte of
unit ``m``) receives::

    E[byte t - 1] + (W_unit(y_unit[m]))[i] + P_byte[i]

Each unit ``k`` and each byte ``i`` gets its own dedicated projection slice (MegaByte-style).
In packed training sequences every document starts like a fresh generation: its first block,
unit and byte use the learned ``*_start`` vectors instead of the previous document's outputs.
During incremental generation, ``project_summary`` runs once per block (a 24-position
word-bounded slot, or 16 bytes with fixed blocks) and ``project_unit`` runs once per 4-byte
unit; individual steps just index the cached slice. Pads that end a word-bounded block are
ordinary inputs here: their targets are never learned.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from mozaik.model.config import MozaikConfig
from mozaik.model.layers import Boundaries, ConvBlock, ConvStack, RMSNorm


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
        self, g: Tensor, states: list[Tensor] | None = None, bounds: Boundaries | None = None
    ) -> tuple[Tensor, list[Tensor]]:
        return self.unit_stack(g, states, bounds)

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
        self, g: Tensor, states: list[Tensor] | None = None, bounds: Boundaries | None = None
    ) -> tuple[Tensor, list[Tensor]]:
        y, s = self.byte_stack(g, states, bounds)
        return self.norm(y), s

    # ---- full sequence (training) --------------------------------------------------------

    def forward(
        self,
        h: Tensor,
        u_enc: Tensor,
        byte_emb: Tensor,
        doc_starts: Tensor | None = None,
    ) -> Tensor:
        """
        Args:
            h: Global outputs (B, nb, d_global).
            u_enc: Encoder unit vectors (B, nu, d_unit), nu = units_per_block * nb.
            byte_emb: Byte embeddings of the input (B, T, d_byte), T = 4 * nu.
            doc_starts: (B, nb) blocks that start a packed document (training only).
        Returns:
            Normalized byte features (B, T, d_byte); position t predicts byte t.
        """
        b, nu, _ = u_enc.shape
        t = byte_emb.shape[1]
        device = u_enc.device
        unit_b = byte_b = None

        block_start = self.block_start.to(h.dtype)
        summaries = torch.cat([block_start.expand(b, 1, -1), h[:, :-1]], dim=1)
        unit_start = self.unit_start.to(u_enc.dtype)
        prev_units = torch.cat([unit_start.expand(b, 1, -1), u_enc[:, :-1]], dim=1)
        if doc_starts is not None:
            unit_b = Boundaries(doc_starts, self.cfg.units_per_block)
            byte_b = Boundaries(doc_starts, self.cfg.block_size)
            summaries = torch.where(doc_starts[..., None], block_start, summaries)
            prev_units = torch.where(unit_b.positions(nu)[..., None], unit_start, prev_units)
        g2 = self.unit_inputs_from_proj(
            prev_units, self.project_summary(summaries), torch.arange(nu, device=device)
        )
        y2, _ = self.decode_units(g2, bounds=unit_b)

        byte_start = self.byte_start.to(byte_emb.dtype)
        prev_bytes = torch.cat([byte_start.expand(b, 1, -1), byte_emb[:, :-1]], dim=1)
        if byte_b is not None:
            prev_bytes = torch.where(byte_b.positions(t)[..., None], byte_start, prev_bytes)
        g1 = self.byte_inputs_from_proj(
            prev_bytes, self.project_unit(y2), torch.arange(t, device=device)
        )
        y1, _ = self.decode_bytes(g1, bounds=byte_b)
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
        self.block_size = cfg.block_size

    def forward(self, h: Tensor, emb: Tensor, doc_starts: Tensor | None = None) -> Tensor:
        x = self.proj(torch.cat([self.norm_h(h), self.norm_e(emb)], dim=-1))
        bounds = None if doc_starts is None else Boundaries(doc_starts, self.block_size)
        y, _ = self.block(x, None, bounds)
        return self.norm_out(y)
