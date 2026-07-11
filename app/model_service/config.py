"""ModelConfig dataclass.

Shared architecture spec. Lives at the top of model_service so every
subdomain (architecture, tokenization, variants) can import it without
crossing subdomain boundaries.

Stays a plain dataclass so it pickles cleanly into every checkpoint as
self-describing metadata.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ModelConfig:
    """Architecture specification for one Savana model."""

    vocab_size: int = 50257
    dim: int = 768
    n_heads: int = 12
    n_kv_heads: int = 4
    max_seq_len: int = 512
    max_loop_iters: int = 6
    prelude_layers: int = 2
    coda_layers: int = 2

    attn_type: str = "gqa"

    kv_lora_rank: int = 512
    q_lora_rank: int = 1536
    qk_rope_head_dim: int = 64
    qk_nope_head_dim: int = 128
    v_head_dim: int = 128

    n_experts: int = 8
    n_shared_experts: int = 1
    n_experts_per_tok: int = 2
    expert_dim: int = 768

    act_threshold: float = 0.99
    rope_theta: float = 10_000.0
    lora_rank: int = 16
    dropout: float = 0.0

    def __post_init__(self) -> None:
        """Validate a freshly-built config. (Pickle skips this on checkpoint load.)"""
        if self.dim % self.n_heads != 0:
            raise ValueError(
                f"dim ({self.dim}) must be divisible by n_heads ({self.n_heads})."
            )
        if self.n_experts_per_tok > self.n_experts:
            raise ValueError(
                f"n_experts_per_tok ({self.n_experts_per_tok}) cannot exceed "
                f"n_experts ({self.n_experts})."
            )
        if self.attn_type not in ("gqa", "mla"):
            raise ValueError(
                f"attn_type must be 'gqa' or 'mla', got {self.attn_type!r}."
            )
        if self.attn_type == "gqa":
            if self.n_heads % self.n_kv_heads != 0:
                raise ValueError(
                    f"n_heads ({self.n_heads}) must be divisible by n_kv_heads "
                    f"({self.n_kv_heads}) for GQA."
                )
            if (self.dim // self.n_heads) % 2 != 0:
                raise ValueError("head_dim (dim // n_heads) must be even for RoPE.")
        elif self.qk_rope_head_dim % 2 != 0:
            raise ValueError("qk_rope_head_dim must be even for RoPE.")
