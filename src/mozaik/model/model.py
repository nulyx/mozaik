"""The full Mozaik model."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from mozaik.model.config import MozaikConfig
from mozaik.model.decoder import LocalDecoder, MTPModule
from mozaik.model.encoder import ByteEncoder
from mozaik.model.global_model import GlobalTransformer
from mozaik.model.layers import init_weights
from mozaik.tokenizer.constants import BOS_ID, END_ID, EOS_ID, PAD_ID, SYSTEM_ID


def document_starts(ids: Tensor, block_size: int) -> Tensor:
    """(B, nb) bool: True where a block starts a document (``<bos>``) or a packed
    conversation (``<|system|>``). Both always start on a block boundary."""
    block_starts = ids[:, ::block_size]
    return (block_starts == BOS_ID) | (block_starts == SYSTEM_ID)


def _has_later_starts(starts: Tensor) -> bool:
    """Whether any document starts after block 0 (always True while compiling)."""
    if starts.shape[1] <= 1:
        return False
    return torch.compiler.is_compiling() or bool(starts[:, 1:].any())


def _mask_from_starts(starts: Tensor) -> Tensor:
    nb = starts.shape[1]
    doc_ids = starts.cumsum(dim=1)
    idx = torch.arange(nb, device=starts.device)
    causal = idx[:, None] >= idx[None, :]
    same_doc = doc_ids[:, :, None] == doc_ids[:, None, :]
    return (same_doc & causal)[:, None, :, :]


def block_document_mask(ids: Tensor, block_size: int) -> Tensor | None:
    """Build a causal block-level attention mask that isolates packed documents/conversations.

    Every pretraining document starts with ``<bos>`` on a block boundary, and every packed
    SFT conversation starts with ``<|system|>`` on a block boundary. Returns ``None`` when
    the sequence contains a single document so SDPA takes the fast ``is_causal=True`` path.
    """
    starts = document_starts(ids, block_size)
    return _mask_from_starts(starts) if _has_later_starts(starts) else None


class MozaikModel(nn.Module):
    """Byte embedding -> two-stage encoder -> global transformer -> two-stage decoder.

    ``forward(ids)`` returns logits aligned with ``ids``: ``logits[:, t]`` predicts
    ``ids[:, t]`` from ``ids[:, :t]``. The shift happens inside the model, so the
    targets of the loss are the input ids themselves.

    Packed sequences are split at ``<bos>`` / ``<|system|>`` blocks: every document is
    computed exactly as if it stood alone (as in generation). The only exception is the
    boundary position itself, whose target (``<bos>`` / ``<|system|>``) is never learned.
    """

    def __init__(self, cfg: MozaikConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_byte)
        self.encoder = ByteEncoder(cfg)
        self.global_model = GlobalTransformer(cfg)
        self.decoder = LocalDecoder(cfg)
        self.lm_head = nn.Linear(cfg.d_byte, cfg.vocab_size, bias=False)
        self.mtp = nn.ModuleList(MTPModule(cfg) for _ in range(cfg.mtp_depth))
        self._init_weights()
        self.set_gradient_checkpointing(cfg.gradient_checkpointing)

    def _init_weights(self) -> None:
        std = self.cfg.init_std
        nn.init.normal_(self.embed.weight, std=std)
        nn.init.normal_(self.lm_head.weight, std=std)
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
        for mtp_mod in self.mtp:
            nn.init.normal_(mtp_mod.proj.weight, std=std)
            init_weights(mtp_mod.block, std, 1)

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        """Recompute byte-level activations in the backward pass to save memory."""
        self.encoder.byte_stack.gradient_checkpointing = enabled
        self.decoder.byte_stack.gradient_checkpointing = enabled

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def logits_from_features(self, y: Tensor) -> Tensor:
        return self.lm_head(y)

    def forward(
        self,
        ids: Tensor,
        return_mtp: bool = False,
        *,
        packed: bool | None = None,
        segments: list[int] | None = None,
    ) -> Tensor | tuple[Tensor, list[Tensor]]:
        """``ids``: (B, T) with T a multiple of the block size -> logits (B, T, vocab).

        With ``return_mtp=True``, returns ``(logits, mtp_logits)`` where ``mtp_logits[d]``
        has shape ``(B, T - d - 1, vocab)`` predicting ``ids[:, d + 1:]``.
        """
        t = ids.shape[1]
        if t % self.cfg.block_size:
            raise ValueError(f"sequence length {t} is not a multiple of {self.cfg.block_size}")
        if t > self.cfg.max_seq_len:
            raise ValueError(f"sequence length {t} exceeds max_seq_len {self.cfg.max_seq_len}")
        x = self.embed(ids)
        starts = document_starts(ids, self.cfg.block_size)
        doc_mask = doc_starts = None
        if packed is None:
            packed = _has_later_starts(starts)
        if packed:
            if segments is None:
                doc_mask = _mask_from_starts(starts)
            doc_starts = starts.clone()
            doc_starts[:, 0] = False  # position 0 already starts from scratch
        u_enc, blocks = self.encoder(x, doc_starts)
        if segments is not None:
            # Each contiguous document runs causal SDPA independently. RoPE restarts at zero.
            chunks = blocks.flatten(0, 1).split(segments)
            h = torch.cat([self.global_model(chunk[None]) for chunk in chunks], 1).reshape_as(
                blocks
            )
        else:
            h = self.global_model(blocks, attn_mask=doc_mask)
        y = self.decoder(h, u_enc, x, doc_starts)
        logits = self.logits_from_features(y)
        if not return_mtp:
            return logits
        mtp_logits: list[Tensor] = []
        h_mtp = y
        for d, mod in enumerate(self.mtp):
            shift = d + 1
            if t <= shift:
                break
            h_mtp = mod(h_mtp[:, :-1], x[:, shift - 1 : -1], doc_starts)
            mtp_logits.append(self.logits_from_features(h_mtp))
        return logits, mtp_logits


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


def training_loss(
    logits: Tensor,
    targets: Tensor,
    mask: Tensor | None = None,
    z_loss_weight: float = 0.0,
    mtp_logits: list[Tensor] | None = None,
    mtp_weight: float = 0.0,
    return_byte_stats: bool = False,
) -> tuple[Tensor, Tensor, Tensor] | tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Training objective combining cross-entropy, optional z-loss, and optional MTP loss.

    Returns ``(total_loss, ce_loss, num_targets)`` so callers backpropagate ``total_loss``
    while logging pure ``ce_loss``. With return_byte_stats append text NLL and byte count.
    """
    base_mask = default_loss_mask(targets) if mask is None else mask.bool()
    logits_f = logits.float()
    flat_logits = logits_f.reshape(-1, logits_f.shape[-1])
    target = targets.reshape(-1).long()
    if z_loss_weight > 0:
        log_z = torch.logsumexp(flat_logits, dim=-1)
        flat_ce = log_z - flat_logits.gather(1, target[:, None]).squeeze(1)
    else:
        flat_ce = F.cross_entropy(flat_logits, target, reduction="none")
    flat_mask = base_mask.reshape(-1).to(flat_ce.dtype)
    n = flat_mask.sum()
    denom = n.clamp(min=1)
    ce_loss = (flat_ce * flat_mask).sum() / denom
    total = ce_loss

    if z_loss_weight > 0.0:
        z_loss = (log_z.pow(2) * flat_mask).sum() / denom
        total = total + z_loss_weight * z_loss

    if mtp_logits and mtp_weight > 0.0:
        mtp_sum = logits_f.new_zeros(())
        mtp_count = logits_f.new_zeros(())
        for d, m_logits in enumerate(mtp_logits):
            shift = d + 1
            m_tgt = targets[:, shift:]
            m_mask = base_mask[:, shift:].clone()
            # Never predict across padding, document ends, or message ends.
            for k in range(shift):
                prev_tok = targets[:, k : targets.shape[1] - shift + k]
                m_mask &= (prev_tok != PAD_ID) & (prev_tok != EOS_ID) & (prev_tok != END_ID)
            # Without targets ``m_loss`` is 0 but stays in the graph (zero gradient), so DDP
            # never sees unused MTP parameters. No host synchronization.
            m_loss, m_n = lm_loss(m_logits, m_tgt, m_mask)
            mtp_sum = mtp_sum + m_loss
            mtp_count = mtp_count + (m_n > 0).to(mtp_count.dtype)
        total = total + mtp_weight * mtp_sum / mtp_count.clamp(min=1.0)

    if return_byte_stats:
        real = base_mask.flatten() & (target < 256)
        return total, ce_loss, n, (flat_ce.detach() * real).sum(), real.sum()
    return total, ce_loss, n


@torch.no_grad()
def count_parameters(cfg: MozaikConfig) -> int:
    """Parameter count without allocating memory."""
    with torch.device("meta"):
        return MozaikModel(cfg).num_parameters()
