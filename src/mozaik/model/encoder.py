"""Two-stage byte encoder: bytes -> units (4x) -> blocks (4x)."""

from __future__ import annotations

from torch import Tensor, nn

from mozaik.model.config import MozaikConfig
from mozaik.model.layers import ConvStack, RMSNorm


class ByteEncoder(nn.Module):
    """Compresses byte embeddings into unit and block vectors.

    The byte embedding itself lives in :class:`MozaikModel` because it is shared with
    the output layer.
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
        self, x: Tensor, states: list[Tensor] | None = None
    ) -> tuple[Tensor, list[Tensor]]:
        return self.byte_stack(x, states)

    def bytes_to_units(self, xb: Tensor) -> Tensor:
        """(B, 4n, d_byte) -> (B, n, d_unit)."""
        b, t, d = xb.shape
        return self.norm1(
            self.down1(xb.reshape(b, t // self.cfg.unit_size, self.cfg.unit_size * d))
        )

    def encode_units(
        self, u: Tensor, states: list[Tensor] | None = None
    ) -> tuple[Tensor, list[Tensor]]:
        return self.unit_stack(u, states)

    def units_to_blocks(self, u: Tensor) -> Tensor:
        """(B, 4m, d_unit) -> (B, m, d_global)."""
        b, n, d = u.shape
        k = self.cfg.units_per_block
        return self.norm2(self.down2(u.reshape(b, n // k, k * d)))

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Byte embeddings (B, T, d_byte) -> unit vectors (B, T/4, d_unit), blocks (B, T/16, d_global)."""
        xb, _ = self.encode_bytes(x)
        u, _ = self.encode_units(self.bytes_to_units(xb))
        return u, self.units_to_blocks(u)
