"""SavanaModel: Prelude -> RecurrentBlock -> Coda -> LM head."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from app.model_service.architecture.primitives import RMSNorm, precompute_rope_freqs
from app.model_service.architecture.recurrent import RecurrentBlock
from app.model_service.architecture.transformer import TransformerBlock
from app.model_service.config import ModelConfig


class SavanaModel(nn.Module):
    """Recurrent-Depth Transformer language model with weight-tied LM head."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg

        self.embed = nn.Embedding(cfg.vocab_size, cfg.dim)

        freqs = precompute_rope_freqs(
            cfg.dim // cfg.n_heads, cfg.max_seq_len, cfg.rope_theta
        )
        self.register_buffer("freqs_cis", freqs)
        freqs_mla = precompute_rope_freqs(
            cfg.qk_rope_head_dim, cfg.max_seq_len, cfg.rope_theta
        )
        self.register_buffer("freqs_cis_mla", freqs_mla)

        self.prelude = nn.ModuleList(
            [TransformerBlock(cfg, use_moe=False) for _ in range(cfg.prelude_layers)]
        )
        self.recurrent = RecurrentBlock(cfg)
        self.coda = nn.ModuleList(
            [TransformerBlock(cfg, use_moe=False) for _ in range(cfg.coda_layers)]
        )

        self.norm = RMSNorm(cfg.dim)
        self.head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        self.head.weight = self.embed.weight

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    @staticmethod
    def _causal_mask(
        seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        mask = torch.full(
            (1, 1, seq_len, seq_len), float("-inf"), device=device, dtype=dtype
        )
        return torch.triu(mask, diagonal=1)

    def forward(
        self,
        input_ids: torch.Tensor,
        n_loops: int | None = None,
        kv_cache: dict | None = None,
        start_pos: int = 0,
    ) -> torch.Tensor:
        T = input_ids.shape[1]
        device = input_ids.device

        x = self.embed(input_ids)
        freqs_cis = (
            self.freqs_cis_mla if self.cfg.attn_type == "mla" else self.freqs_cis
        )[start_pos : start_pos + T]
        mask = self._causal_mask(T, device, x.dtype) if T > 1 else None

        for i, layer in enumerate(self.prelude):
            x = layer(x, freqs_cis, mask, kv_cache, cache_key=f"prelude_{i}")

        e = x
        x = self.recurrent(x, e, freqs_cis, mask, n_loops, kv_cache)

        for i, layer in enumerate(self.coda):
            x = layer(x, freqs_cis, mask, kv_cache, cache_key=f"coda_{i}")

        return self.head(self.norm(x))

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        n_loops: int = 8,
        temperature: float = 1.0,
        top_k: int = 50,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        """Autoregressive generation with KV caching.

        `temperature <= 0` selects greedily (argmax). `top_k` is clamped to the
        vocabulary size. When `eos_token_id` is given, generation stops early
        once every sequence in the batch has emitted it.
        """
        kv_cache: dict = {}
        prompt_len = input_ids.shape[1]
        greedy = temperature <= 0.0
        k = min(top_k, self.head.weight.shape[0]) if top_k > 0 else 0
        finished = torch.zeros(
            input_ids.shape[0], dtype=torch.bool, device=input_ids.device
        )
        for step in range(max_new_tokens):
            if step == 0:
                cur_ids = input_ids
                start_pos = 0
            else:
                cur_ids = input_ids[:, -1:]
                start_pos = prompt_len + step - 1
            logits = self.forward(
                cur_ids, n_loops=n_loops, kv_cache=kv_cache, start_pos=start_pos
            )
            logits = logits[:, -1, :]
            if greedy:
                next_tok = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if k > 0:
                    v, _ = logits.topk(k)
                    logits[logits < v[:, -1:]] = float("-inf")
                probs = F.softmax(logits, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat([input_ids, next_tok], dim=1)
            if eos_token_id is not None:
                finished = finished | (next_tok.squeeze(-1) == eos_token_id)
                if bool(finished.all()):
                    break
        return input_ids

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def spectral_radius(self) -> float:
        """Largest value of the LTI injection's diagonal A matrix."""
        return self.recurrent.injection.get_A().max().item()
