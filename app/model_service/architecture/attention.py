"""Attention factory: selects GQA or MLA based on ModelConfig.attn_type."""

from __future__ import annotations

import torch.nn as nn

from app.model_service.architecture.attention_gqa import GQAttention
from app.model_service.architecture.attention_mla import MLAttention
from app.model_service.config import ModelConfig


def build_attention(cfg: ModelConfig) -> nn.Module:
    """Instantiate the attention module selected by `cfg.attn_type`."""
    if cfg.attn_type == "mla":
        return MLAttention(cfg)
    if cfg.attn_type == "gqa":
        return GQAttention(cfg)
    raise ValueError(
        f"Unknown attn_type: {cfg.attn_type!r}. Expected 'gqa' or 'mla'."
    )
