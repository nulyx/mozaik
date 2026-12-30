"""Two-stage byte encoder: bytes -> units (4x) -> blocks (6 units for word-bounded, 4 for fixed)."""

from __future__ import annotations

from torch import Tensor, nn

from mozaik.model.config import MozaikConfig
from mozaik.model.layers import Boundaries, ConvStack, RMSNorm


class ByteEncoder(nn.Module):
    """Compresses byte embeddings into unit and block vectors.

    The byte embedding itself lives in :class:`MozaikModel` because the local decoder
    also reads it (the previous byte of every position).
    """

    def __init__(self, cfg: MozaikConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.byte_stack = ConvStack(
            cfg.enc_byte_layers, cfg.d_byte, cfg.byte_mlp, cfg.byte_kernel, cfg.norm_eps
        )
        self.down1 = nn.Linear(cfg.unit_size * cfg.d_byte, cfg.d_unit, bias=False)
        self.norm1 = RMSNorm(cfg.d_unit, cfg.norm_eps)
        self.unit_stack = ConvStack(
            cfg.enc_unit_layers, cfg.d_unit, cfg.unit_mlp, cfg.unit_kernel, cfg.norm_eps
        )
        self.down2 = nn.Linear(cfg.units_per_block * cfg.d_unit, cfg.d_global, bias=False)
        self.norm2 = RMSNorm(cfg.d_global, cfg.norm_eps)

    def encode_bytes(
        self, x: Tensor, states: list[Tensor] | None = None, bounds: Boundaries | None = None
    ) -> tuple[Tensor, list[Tensor]]:
        return self.byte_stack(x, states, bounds)

    def bytes_to_units(self, xb: Tensor) -> Tensor:
        """(B, 4n, d_byte) -> (B, n, d_unit)."""
        b, t, d = xb.shape
        return self.norm1(
            self.down1(xb.reshape(b, t // self.cfg.unit_size, self.cfg.unit_size * d))
        )

    def encode_units(
        self, u: Tensor, states: list[Tensor] | None = None, bounds: Boundaries | None = None
    ) -> tuple[Tensor, list[Tensor]]:
        return self.unit_stack(u, states, bounds)

    def units_to_blocks(self, u: Tensor) -> Tensor:
        """(B, k*m, d_unit) -> (B, m, d_global), k = units_per_block."""
        b, n, d = u.shape
        k = self.cfg.units_per_block
        return self.norm2(self.down2(u.reshape(b, n // k, k * d)))

    def forward(self, x: Tensor, doc_starts: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Byte embeddings (B, T, d_byte) -> units (B, T/4, d_unit), blocks (B, T/block, d_global).

        ``doc_starts`` (B, T/block): blocks that start a packed document; the convolutions then
        never read across a document boundary.
        """
        byte_b = unit_b = None
        if doc_starts is not None:
            byte_b = Boundaries(doc_starts, self.cfg.block_size)
            unit_b = Boundaries(doc_starts, self.cfg.units_per_block)
        xb, _ = self.encode_bytes(x, bounds=byte_b)
        u, _ = self.encode_units(self.bytes_to_units(xb), bounds=unit_b)
        return u, self.units_to_blocks(u)
