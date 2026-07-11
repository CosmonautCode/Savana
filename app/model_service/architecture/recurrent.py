"""Recurrent-Depth Transformer block: the looped core of Savana."""

from __future__ import annotations

import torch
import torch.nn as nn

from app.model_service.architecture.primitives import RMSNorm
from app.model_service.architecture.transformer import TransformerBlock
from app.model_service.config import ModelConfig


def _loop_embedding_table(
    max_loops: int,
    dim: int,
    loop_dim: int,
    theta: float = 10_000.0,
) -> torch.Tensor:
    """Sinusoidal loop-index signal for each iteration, packed into one table.

    The recurrent block reuses the same weights every iteration; without this
    signal it cannot tell early iterations from late ones. The values depend
    only on the iteration index, so they are precomputed once rather than
    rebuilt on every forward pass.
    """
    steps = torch.arange(max_loops, dtype=torch.float32).unsqueeze(1)
    freqs = 1.0 / (
        theta ** (torch.arange(0, loop_dim, 2, dtype=torch.float32) / loop_dim)
    )
    angles = steps * freqs.unsqueeze(0)
    emb = torch.cat([angles.sin(), angles.cos()], dim=-1)[:, :loop_dim]
    table = torch.zeros(max_loops, dim, dtype=torch.float32)
    table[:, : emb.shape[1]] = emb
    return table


class LoRAAdapter(nn.Module):
    """Depth-wise LoRA adaptation for the recurrent block (Bae et al., 2024).

    Shared down/up projections plus a per-loop scale vector. Clamps the loop
    index at inference so n_loops can exceed the trained max_loop_iters.
    """

    def __init__(self, dim: int, rank: int, max_loops: int):
        super().__init__()
        self.down = nn.Linear(dim, rank, bias=False)
        # Zero-init the up-projection so the adapter is a no-op at init (standard
        # LoRA); otherwise it injects random noise into the recurrent state.
        self.B = nn.Parameter(torch.zeros(rank, dim))
        self.scale = nn.Embedding(max_loops, rank)

    def forward(self, x: torch.Tensor, loop_t: int) -> torch.Tensor:
        max_t = self.scale.num_embeddings - 1
        t_idx = loop_t if loop_t <= max_t else max_t
        s = self.scale(torch.tensor(t_idx, device=x.device))
        return (self.down(x) * s) @ self.B


class LTIInjection(nn.Module):
    """Stable input injection: h_{t+1} = A*h + B*e + transformer_out.

    A is a diagonal matrix parameterised so 0 < A_i < 1 always, guaranteeing
    spectral radius < 1 and preventing the recurrent state from diverging.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.log_A = nn.Parameter(torch.zeros(dim))
        self.log_dt = nn.Parameter(torch.zeros(1))
        self.B = nn.Parameter(torch.ones(dim) * 0.1)

    def get_A(self) -> torch.Tensor:
        """Discretised diagonal A; values strictly in (0, 1)."""
        return torch.exp(-torch.exp((self.log_dt + self.log_A).clamp(-20, 20)))

    def forward(
        self,
        h: torch.Tensor,
        e: torch.Tensor,
        transformer_out: torch.Tensor,
    ) -> torch.Tensor:
        return self.get_A() * h + self.B * e + transformer_out


class ACTHalting(nn.Module):
    """Adaptive Computation Time halting probability per token (Graves, 2016)."""

    def __init__(self, dim: int):
        super().__init__()
        self.halt = nn.Linear(dim, 1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.halt(h)).squeeze(-1)


class RecurrentBlock(nn.Module):
    """The looped block: one TransformerBlock applied T times with input injection."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.block = TransformerBlock(cfg, use_moe=True)
        self.injection = LTIInjection(cfg.dim)
        self.act = ACTHalting(cfg.dim)
        self.lora = LoRAAdapter(cfg.dim, cfg.lora_rank, cfg.max_loop_iters)
        self.norm = RMSNorm(cfg.dim)
        self.loop_dim = cfg.dim // 8
        self.register_buffer(
            "loop_embeddings",
            _loop_embedding_table(cfg.max_loop_iters, cfg.dim, self.loop_dim),
            persistent=False,
        )

    def _loop_embeddings(self, n_loops: int, h: torch.Tensor) -> torch.Tensor:
        """Loop-index table on h's device/dtype, extended if extrapolating depth."""
        table = self.loop_embeddings
        if n_loops > table.shape[0]:
            table = _loop_embedding_table(n_loops, self.cfg.dim, self.loop_dim)
        return table.to(device=h.device, dtype=h.dtype)

    def forward(
        self,
        h: torch.Tensor,
        e: torch.Tensor,
        freqs_cis: torch.Tensor,
        mask: torch.Tensor | None = None,
        n_loops: int | None = None,
        kv_cache: dict | None = None,
    ) -> torch.Tensor:
        n_loops = n_loops or self.cfg.max_loop_iters
        B, T, _ = h.shape

        halted = torch.zeros(B, T, device=h.device, dtype=torch.bool)
        cumulative_p = torch.zeros(B, T, device=h.device)
        h_out = torch.zeros_like(h)
        loop_emb = self._loop_embeddings(n_loops, h)

        for t in range(n_loops):
            combined = self.norm(h + loop_emb[t] + e)
            cache_key = f"recurrent_loop_{t}"
            trans_out = self.block(combined, freqs_cis, mask, kv_cache, cache_key)
            trans_out = trans_out + self.lora(trans_out, t)
            h = self.injection(h, e, trans_out)

            p = self.act(h)
            still_running = ~halted
            remainder = (1.0 - cumulative_p).clamp(min=0)
            weight = torch.where(
                cumulative_p + p >= self.cfg.act_threshold,
                remainder,
                p,
            )
            weight = weight * still_running.float()
            h_out = h_out + weight.unsqueeze(-1) * h

            cumulative_p = cumulative_p + p * still_running.float()
            halted = halted | (cumulative_p >= self.cfg.act_threshold)

            if halted.all() and kv_cache is None:
                break

        # ACT remainder: tokens that never crossed the threshold within n_loops
        # get their leftover weight assigned to the final state, so every token's
        # halting weights sum to 1 (otherwise they are silently under-weighted).
        still_running = ~halted
        if still_running.any():
            remainder = (1.0 - cumulative_p).clamp(min=0)
            h_out = h_out + (remainder * still_running.float()).unsqueeze(-1) * h

        return h_out
