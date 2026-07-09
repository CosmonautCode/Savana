"""Named architecture presets keyed by parameter-size label.

Sizes selectable via `AppSettings.size`:
    7m, 15m, 75m, 100m, 250m, 500m, 750m, 1b

Labels approximate total checkpoint params (embedding + transformer + MoE).
The GPT-2 tokenizer's 50,257-token embedding adds ~50k × dim params to
each variant; that floor is why the smallest entry is 7m rather than 1m.
The recurrent block weight is shared across every loop iteration, so
`max_loop_iters` adds compute without adding parameters.
"""

from __future__ import annotations

from typing import Callable

from app.model_service.config import ModelConfig


def variant_7m() -> ModelConfig:
    """~7M total. Embedding 6.4M plus a ~0.5M transformer. Smoke tests only."""
    return ModelConfig(
        vocab_size=50257, dim=128, n_heads=4, n_kv_heads=2,
        max_seq_len=512, max_loop_iters=3,
        prelude_layers=1, coda_layers=1,
        attn_type="gqa",
        n_experts=2, n_shared_experts=1, n_experts_per_tok=1, expert_dim=128,
        act_threshold=0.99, rope_theta=10_000.0, lora_rank=4, dropout=0.0,
    )


def variant_15m() -> ModelConfig:
    """~15M total. Architecture debugging that fits on CPU in seconds."""
    return ModelConfig(
        vocab_size=50257, dim=256, n_heads=4, n_kv_heads=2,
        max_seq_len=512, max_loop_iters=4,
        prelude_layers=1, coda_layers=1,
        attn_type="gqa",
        n_experts=4, n_shared_experts=1, n_experts_per_tok=2, expert_dim=256,
        act_threshold=0.99, rope_theta=10_000.0, lora_rank=8, dropout=0.0,
    )


def variant_75m() -> ModelConfig:
    """~75M total. Default local-training size for an 8 GB GPU."""
    return ModelConfig(
        vocab_size=50257, dim=768, n_heads=12, n_kv_heads=4,
        max_seq_len=512, max_loop_iters=6,
        prelude_layers=2, coda_layers=2,
        attn_type="gqa",
        n_experts=8, n_shared_experts=1, n_experts_per_tok=2, expert_dim=768,
        act_threshold=0.99, rope_theta=10_000.0, lora_rank=16, dropout=0.0,
    )


def variant_100m() -> ModelConfig:
    """~100M total. Step up from 75m on the same GPU class."""
    return ModelConfig(
        vocab_size=50257, dim=896, n_heads=14, n_kv_heads=2,
        max_seq_len=512, max_loop_iters=6,
        prelude_layers=2, coda_layers=2,
        attn_type="gqa",
        n_experts=8, n_shared_experts=2, n_experts_per_tok=2, expert_dim=1024,
        act_threshold=0.99, rope_theta=10_000.0, lora_rank=20, dropout=0.0,
    )


def variant_250m() -> ModelConfig:
    """~250M total. 20 routed + 3 shared experts, expert_dim 2x dim."""
    return ModelConfig(
        vocab_size=50257, dim=1024, n_heads=16, n_kv_heads=4,
        max_seq_len=512, max_loop_iters=8,
        prelude_layers=2, coda_layers=2,
        attn_type="gqa",
        n_experts=20, n_shared_experts=3, n_experts_per_tok=2, expert_dim=2048,
        act_threshold=0.99, rope_theta=10_000.0, lora_rank=32, dropout=0.0,
    )


def variant_500m() -> ModelConfig:
    """~500M total. 36 routed + 2 shared experts at expert_dim 2.5k. 16 GB+ GPU."""
    return ModelConfig(
        vocab_size=50257, dim=1280, n_heads=16, n_kv_heads=4,
        max_seq_len=512, max_loop_iters=10,
        prelude_layers=2, coda_layers=2,
        attn_type="gqa",
        n_experts=36, n_shared_experts=2, n_experts_per_tok=2, expert_dim=2560,
        act_threshold=0.99, rope_theta=10_000.0, lora_rank=40, dropout=0.0,
    )


def variant_750m() -> ModelConfig:
    """~750M total. 34 routed + 4 shared experts at expert_dim 3k. 24 GB+ GPU."""
    return ModelConfig(
        vocab_size=50257, dim=1536, n_heads=16, n_kv_heads=4,
        max_seq_len=1024, max_loop_iters=12,
        prelude_layers=2, coda_layers=2,
        attn_type="gqa",
        n_experts=34, n_shared_experts=4, n_experts_per_tok=2, expert_dim=3072,
        act_threshold=0.99, rope_theta=10_000.0, lora_rank=48, dropout=0.0,
    )


def variant_1b() -> ModelConfig:
    """~1.1B total. MLA attention for compressed KV cache. 24 GB+ GPU."""
    return ModelConfig(
        vocab_size=50257, dim=2048, n_heads=16, n_kv_heads=4,
        max_seq_len=4096, max_loop_iters=16,
        prelude_layers=2, coda_layers=2,
        attn_type="mla",
        kv_lora_rank=256, q_lora_rank=512,
        qk_rope_head_dim=32, qk_nope_head_dim=64, v_head_dim=64,
        n_experts=64, n_shared_experts=2, n_experts_per_tok=4, expert_dim=2048,
        act_threshold=0.99, rope_theta=500_000.0, lora_rank=8,
    )


_VARIANTS: dict[str, Callable[[], ModelConfig]] = {
    "7m": variant_7m,
    "15m": variant_15m,
    "75m": variant_75m,
    "100m": variant_100m,
    "250m": variant_250m,
    "500m": variant_500m,
    "750m": variant_750m,
    "1b": variant_1b,
}


def get_variant(size: str) -> ModelConfig:
    """Return a fresh ModelConfig for the given size label."""
    if size not in _VARIANTS:
        registered = ", ".join(_VARIANTS.keys())
        raise KeyError(f"Unknown size {size!r}. Registered: {registered}")
    return _VARIANTS[size]()


def list_variants() -> list[str]:
    """Names of all registered sizes, smallest to largest."""
    return list(_VARIANTS.keys())
