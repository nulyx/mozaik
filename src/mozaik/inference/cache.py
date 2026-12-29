"""Generation state: KV caches of the global transformer and convolution states."""

from __future__ import annotations

from dataclasses import dataclass, field

from torch import Tensor

from mozaik.model.layers import KVCache


@dataclass
class GenerationState:
    """Everything needed to continue generating from position ``t``.

    Invariant: :meth:`Generator.next_logits` is called once for position ``t`` and
    :meth:`Generator.feed` then appends the token at ``t``.
    """

    kv: list[KVCache]
    summary: Tensor  # (1, 1, d_global) summary of the current block
    prev_unit: Tensor  # (1, 1, d_unit) encoder vector of the last completed unit
    prev_byte: Tensor  # (1, 1, d_byte) embedding of the last token
    t: int = 0
    n_blocks: int = 0
    enc_byte_states: list[Tensor] | None = None
    enc_unit_states: list[Tensor] | None = None
    dec_unit_states: list[Tensor] | None = None
    dec_byte_states: list[Tensor] | None = None
    enc_byte_buf: list[Tensor] = field(default_factory=list)
    enc_unit_buf: list[Tensor] = field(default_factory=list)
    unit_ctx: Tensor | None = None
    pending: bool = False  # True after next_logits, until feed
    tokens: list[int] = field(default_factory=list)

    def memory_bytes(self) -> int:
        """Approximate memory used by the caches."""
        total = sum(c.k.numel() * c.k.element_size() * 2 for c in self.kv)
        for group in (
            self.enc_byte_states,
            self.enc_unit_states,
            self.dec_unit_states,
            self.dec_byte_states,
        ):
            total += sum(s.numel() * s.element_size() for s in group or [])
        return total


@dataclass
class BatchedGenerationState:
    """Batched state for ``B`` independent sequences with arbitrary prompt lengths."""

    kv: list[KVCache]
    summary: Tensor  # (B, 1, d_global)
    prev_unit: Tensor  # (B, 1, d_unit)
    prev_byte: Tensor  # (B, 1, d_byte)
    unit_ctx: Tensor  # (B, 1, d_unit)
    t: Tensor  # (B,) int64 current position per sequence
    n_blocks: Tensor  # (B,) int64 completed blocks per sequence
    enc_byte_states: list[Tensor]
    enc_unit_states: list[Tensor]
    dec_unit_states: list[Tensor]
    dec_byte_states: list[Tensor]
    enc_byte_buf: Tensor  # (B, unit_size, d_byte)
    enc_byte_len: Tensor  # (B,) int64
    enc_unit_buf: Tensor  # (B, units_per_block, d_unit)
    enc_unit_len: Tensor  # (B,) int64
    tokens: list[list[int]] = field(default_factory=list)
    pending: bool = False

    @property
    def batch_size(self) -> int:
        return int(self.t.shape[0])

    def memory_bytes(self) -> int:
        total = sum(c.k.numel() * c.k.element_size() * 2 for c in self.kv)
        for group in (
            self.enc_byte_states,
            self.enc_unit_states,
            self.dec_unit_states,
            self.dec_byte_states,
        ):
            total += sum(s.numel() * s.element_size() for s in group)
        return total
