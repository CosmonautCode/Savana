"""Grouped Query Attention with optional Flash Attention 2."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from app.model_service.architecture.primitives import apply_rope
from app.model_service.config import ModelConfig

try:
    from flash_attn import flash_attn_func

    _HAS_FLASH_ATTN = True
except ImportError:
    _HAS_FLASH_ATTN = False


class GQAttention(nn.Module):
    """Grouped Query Attention (Ainslie et al., 2023).

    Uses fewer KV heads than Q heads. Falls back to manual scaled dot product
    when flash-attn is not installed.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.dim // cfg.n_heads
        self.groups = cfg.n_heads // cfg.n_kv_heads

        self.wq = nn.Linear(cfg.dim, cfg.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_heads * self.head_dim, cfg.dim, bias=False)
        self.dropout_p = cfg.dropout

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        mask: torch.Tensor | None = None,
        kv_cache: dict | None = None,
        cache_key: str = "default",
    ) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim)

        q = apply_rope(q, freqs_cis)
        k = apply_rope(k, freqs_cis)

        if kv_cache is not None:
            if cache_key in kv_cache:
                k = torch.cat([kv_cache[cache_key]["k"], k], dim=1)
                v = torch.cat([kv_cache[cache_key]["v"], v], dim=1)
            kv_cache[cache_key] = {"k": k.detach(), "v": v.detach()}

        if _HAS_FLASH_ATTN:
            return self._forward_flash(q, k, v, mask, B, T)
        return self._forward_manual(q, k, v, mask, B, T)

    def _forward_flash(self, q, k, v, mask, B, T):
        orig_dtype = q.dtype
        q = q.to(torch.bfloat16)
        k = k.to(torch.bfloat16)
        v = v.to(torch.bfloat16)
        dropout_p = self.dropout_p if self.training else 0.0
        out = flash_attn_func(q, k, v, dropout_p=dropout_p, causal=(mask is not None))
        out = out.to(orig_dtype).contiguous().view(B, T, -1)
        return self.wo(out)

    def _forward_manual(self, q, k, v, mask, B, T):
        k = k.repeat_interleave(self.groups, dim=2)
        v = v.repeat_interleave(self.groups, dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        dropout_p = self.dropout_p if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=mask is not None, dropout_p=dropout_p
        )
        out = out.transpose(1, 2).contiguous().view(B, T, -1)
        return self.wo(out)
