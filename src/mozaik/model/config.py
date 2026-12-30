"""Model configuration and presets (see docs/mimari.md)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace

from mozaik.tokenizer.constants import (
    BLOCK_MODE,
    UNIT_SIZE,
    UNITS_PER_BLOCK,
    VOCAB_SIZE,
    WORD_MIN_FILL,
)
from mozaik.tokenizer.layout import BlockLayout


@dataclass(frozen=True)
class MozaikConfig:
    """Hyperparameters of the hierarchical byte model."""

    vocab_size: int = VOCAB_SIZE
    max_seq_len: int = 24_576  # positions; 1,024 blocks (~20,500 text bytes with word blocks)
    unit_size: int = UNIT_SIZE  # bytes per unit
    units_per_block: int = UNITS_PER_BLOCK  # units per block: 6 (24-position slot), fixed: 4
    # "word": a block closes at the first whitespace once it holds word_min_fill tokens (or when
    # its slot is full) and the rest is <pad>; "fixed": blocks are always full (docs/mimari.md).
    block_mode: str = BLOCK_MODE
    word_min_fill: int = WORD_MIN_FILL

    d_byte: int = 384
    d_unit: int = 640
    d_global: int = 1024

    enc_byte_layers: int = 2
    enc_unit_layers: int = 2
    dec_unit_layers: int = 2
    dec_byte_layers: int = 3

    byte_mlp: int = 1024
    unit_mlp: int = 1792
    global_mlp: int = 2816

    global_layers: int = 24
    global_heads: int = 16
    global_kv_heads: int = 4

    byte_kernel: int = 7
    unit_kernel: int = 5

    rope_theta: float = 100_000.0
    rope_scale: float = 1.0  # >1.0 activates YaRN context extension
    rope_orig_max_blocks: int | None = None  # original block length for YaRN when scaled
    # Sequential multi-byte prediction heads (training only). Off by default: the global model
    # already predicts a whole block ahead and the head cost ~6 % of training compute (DEVLOG).
    mtp_depth: int = 0
    norm_eps: float = 1e-5
    init_std: float = 0.02
    gradient_checkpointing: bool = False

    def __post_init__(self) -> None:
        if self.d_global % self.global_heads:
            raise ValueError("d_global must be divisible by global_heads")
        if self.head_dim % 2:
            raise ValueError("head_dim (d_global // global_heads) must be even")
        if self.global_heads % self.global_kv_heads:
            raise ValueError("global_heads must be divisible by global_kv_heads")
        if self.max_seq_len % self.block_size:
            raise ValueError("max_seq_len must be a multiple of the block size")
        _ = self.layout  # validates block_mode and word_min_fill
        if self.rope_scale < 1.0:
            raise ValueError("rope_scale must be >= 1.0")
        if self.mtp_depth < 0:
            raise ValueError("mtp_depth must be >= 0")
        # Packed documents start on block boundaries; keeping each document's convolutions
        # inside the document (layers.Boundaries) needs starts >= kernel - 1 apart.
        if not 1 <= self.byte_kernel <= self.block_size + 1:
            raise ValueError("byte_kernel must be between 1 and block_size + 1")
        if not 1 <= self.unit_kernel <= self.units_per_block + 1:
            raise ValueError("unit_kernel must be between 1 and units_per_block + 1")

    @property
    def block_size(self) -> int:
        return self.unit_size * self.units_per_block

    @property
    def layout(self) -> BlockLayout:
        """How token streams are cut into blocks for this model."""
        return BlockLayout(self.block_mode, self.block_size, self.word_min_fill)

    @property
    def max_blocks(self) -> int:
        return self.max_seq_len // self.block_size

    @property
    def head_dim(self) -> int:
        return self.d_global // self.global_heads

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> MozaikConfig:
        known = {f.name for f in fields(cls)}
        values = {k: v for k, v in data.items() if k in known}
        if "block_mode" not in values:  # saved before v0.8.35: fixed 16-byte blocks
            values["block_mode"] = "fixed"
            values.setdefault("units_per_block", 4)
            values.setdefault("max_seq_len", 16_384)
        return cls(**values)


PRESETS: dict[str, MozaikConfig] = {
    "mozaik-300m": MozaikConfig(),
    "mozaik-20m": MozaikConfig(
        d_byte=192,
        d_unit=320,
        d_global=512,
        dec_byte_layers=2,
        byte_mlp=512,
        unit_mlp=896,
        global_mlp=1408,
        global_layers=6,
        global_heads=8,
        global_kv_heads=2,
    ),
    # Very small model for tests and CPU smoke runs.
    "mozaik-tiny": MozaikConfig(
        max_seq_len=384,
        d_byte=32,
        d_unit=48,
        d_global=64,
        enc_byte_layers=1,
        enc_unit_layers=1,
        dec_unit_layers=1,
        dec_byte_layers=2,
        byte_mlp=64,
        unit_mlp=96,
        global_mlp=128,
        global_layers=2,
        global_heads=4,
        global_kv_heads=2,
        mtp_depth=1,  # keeps the MTP code path covered by the tests
    ),
}


def get_config(name: str, **overrides) -> MozaikConfig:
    """Return a preset, optionally with some fields replaced."""
    if name not in PRESETS:
        raise KeyError(f"unknown model {name!r}; known: {sorted(PRESETS)}")
    return replace(PRESETS[name], **overrides)
