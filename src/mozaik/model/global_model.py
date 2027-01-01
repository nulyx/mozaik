"""Global transformer over blocks."""

from __future__ import annotations

from torch import Tensor, nn

from mozaik.model.config import MozaikConfig
from mozaik.model.layers import KVCache, RMSNorm, RotaryEmbedding, TransformerBlock


class GlobalTransformer(nn.Module):
    def __init__(self, cfg: MozaikConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.checkpoint_every = 0
        self.layers = nn.ModuleList(
            TransformerBlock(
                cfg.d_global, cfg.global_heads, cfg.global_kv_heads, cfg.global_mlp, cfg.norm_eps
            )
            for _ in range(cfg.global_layers)
        )
        self.norm = RMSNorm(cfg.d_global, cfg.norm_eps)
        self.rope = RotaryEmbedding(
            cfg.head_dim,
            cfg.rope_theta,
            cfg.max_blocks,
            scale=cfg.rope_scale,
            orig_max_len=cfg.rope_orig_max_blocks,
        )

    def new_caches(self, batch: int, device, dtype) -> list[KVCache]:
        cfg = self.cfg
        return [
            KVCache(batch, cfg.global_kv_heads, cfg.max_blocks, cfg.head_dim, device, dtype)
            for _ in self.layers
        ]

    def forward(
        self,
        blocks: Tensor,
        start: int | Tensor = 0,
        caches: list[KVCache] | None = None,
        cache_indices: Tensor | None = None,
        attn_mask: Tensor | None = None,
    ) -> Tensor:
        """Blocks (B, n, d_global) at positions ``start..start+n-1`` -> outputs (B, n, d_global)."""
        rope = self.rope(start, blocks.shape[1], blocks.device)
        x = blocks
        for i, layer in enumerate(self.layers):
            if (
                self.training
                and self.checkpoint_every
                and caches is None
                and (i + 1) % self.checkpoint_every == 0
            ):
                from torch.utils.checkpoint import checkpoint

                x = checkpoint(layer, x, rope, None, None, attn_mask, use_reentrant=False)
            else:
                x = layer(x, rope, None if caches is None else caches[i], cache_indices, attn_mask)
        return self.norm(x)
