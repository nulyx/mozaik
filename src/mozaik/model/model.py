"""The full Mozaik model."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from mozaik.model.config import MozaikConfig
from mozaik.model.decoder import LocalDecoder
from mozaik.model.encoder import ByteEncoder
from mozaik.model.global_model import GlobalTransformer
from mozaik.model.layers import init_weights
from mozaik.tokenizer.constants import BOS_ID, PAD_ID


class MozaikModel(nn.Module):
    """Byte embedding -> two-stage encoder -> global transformer -> two-stage decoder.

    ``forward(ids)`` returns logits aligned with ``ids``: ``logits[:, t]`` predicts
    ``ids[:, t]`` from ``ids[:, :t]``. The shift happens inside the model, so the
    targets of the loss are the input ids themselves.
    """

    def __init__(self, cfg: MozaikConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_byte)
        self.encoder = ByteEncoder(cfg)
        self.global_model = GlobalTransformer(cfg)
        self.decoder = LocalDecoder(cfg)
        self._init_weights()
        self.set_gradient_checkpointing(cfg.gradient_checkpointing)

    def _init_weights(self) -> None:
        std = self.cfg.init_std
        nn.init.normal_(self.embed.weight, std=std)
        init_weights(self.encoder.byte_stack, std, self.cfg.enc_byte_layers)
        init_weights(self.encoder.unit_stack, std, self.cfg.enc_unit_layers)
        nn.init.normal_(self.encoder.down1.weight, std=std)
        nn.init.normal_(self.encoder.down2.weight, std=std)
        init_weights(self.global_model, std, self.cfg.global_layers)
        init_weights(self.decoder.unit_stack, std, self.cfg.dec_unit_layers)
        init_weights(self.decoder.byte_stack, std, self.cfg.dec_byte_layers)
        for m in (
            self.decoder.summary_proj,
            self.decoder.unit_proj,
            self.decoder.unit_pos,
            self.decoder.byte_pos,
        ):
            nn.init.normal_(m.weight, std=std)

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        """Recompute byte-level activations in the backward pass to save memory."""
        self.encoder.byte_stack.gradient_checkpointing = enabled
        self.decoder.byte_stack.gradient_checkpointing = enabled

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def logits_from_features(self, y: Tensor) -> Tensor:
        return F.linear(y, self.embed.weight)

    def forward(self, ids: Tensor) -> Tensor:
        """``ids``: (B, T) with T a multiple of the block size -> logits (B, T, vocab)."""
        t = ids.shape[1]
        if t % self.cfg.block_size:
            raise ValueError(f"sequence length {t} is not a multiple of {self.cfg.block_size}")
        if t > self.cfg.max_seq_len:
            raise ValueError(f"sequence length {t} exceeds max_seq_len {self.cfg.max_seq_len}")
        x = self.embed(ids)
        u_enc, blocks = self.encoder(x)
        h = self.global_model(blocks)
        y = self.decoder(h, u_enc, x)
        return self.logits_from_features(y)


def default_loss_mask(ids: Tensor) -> Tensor:
    """Learn every target except padding and document starts."""
    return (ids != PAD_ID) & (ids != BOS_ID)


def lm_loss(logits: Tensor, targets: Tensor, mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """Mean cross-entropy (float32) over masked positions.

    Returns ``(loss, num_targets)``. ``num_targets`` lets callers combine batches exactly.
    """
    if mask is None:
        mask = default_loss_mask(targets)
    flat = F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1).long(), reduction="none"
    )
    mask = mask.reshape(-1).to(flat.dtype)
    n = mask.sum()
    return (flat * mask).sum() / n.clamp(min=1), n


@torch.no_grad()
def count_parameters(cfg: MozaikConfig) -> int:
    """Parameter count without allocating memory."""
    with torch.device("meta"):
        return MozaikModel(cfg).num_parameters()
