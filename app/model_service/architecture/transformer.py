"""Standard pre-norm transformer block with swappable attention and FFN."""

from __future__ import annotations

import torch
import torch.nn as nn

from app.model_service.architecture.attention import build_attention
from app.model_service.architecture.moe import Expert, MoEFFN
from app.model_service.architecture.primitives import RMSNorm
from app.model_service.config import ModelConfig


class TransformerBlock(nn.Module):
    """Pre-norm transformer block used in prelude, coda, and recurrent loop.

    Selects MoE or dense FFN via `use_moe`. Attention type comes from cfg.
    """

    def __init__(self, cfg: ModelConfig, use_moe: bool = False):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.dim)
        self.ffn_norm = RMSNorm(cfg.dim)
        self.attn = build_attention(cfg)
        self.ffn = MoEFFN(cfg) if use_moe else Expert(cfg.dim, cfg.dim * 4 // 3)
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        mask: torch.Tensor | None = None,
        kv_cache: dict | None = None,
        cache_key: str = "default",
    ) -> torch.Tensor:
        x = x + self.resid_drop(
            self.attn(self.attn_norm(x), freqs_cis, mask, kv_cache, cache_key)
        )
        x = x + self.resid_drop(self.ffn(self.ffn_norm(x)))
        return x
