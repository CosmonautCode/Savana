"""Mixture-of-Experts FFN (DeepSeekMoE)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from app.model_service.config import ModelConfig


class Expert(nn.Module):
    """Single SwiGLU feed-forward expert."""

    def __init__(self, dim: int, expert_dim: int):
        super().__init__()
        self.gate = nn.Linear(dim, expert_dim, bias=False)
        self.up = nn.Linear(dim, expert_dim, bias=False)
        self.down = nn.Linear(expert_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class MoEFFN(nn.Module):
    """Fine-grained Mixture-of-Experts FFN (Dai et al., 2024).

    Routed experts: top-K per token via a learned router with an aux-loss-free
    load-balancing bias on selection (not on gating weights). Shared experts
    always fire, absorbing common patterns.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_experts = cfg.n_experts
        self.n_shared = cfg.n_shared_experts
        self.topk = cfg.n_experts_per_tok

        self.router = nn.Linear(cfg.dim, cfg.n_experts, bias=False)
        self.register_buffer("router_bias", torch.zeros(cfg.n_experts))
        # Aux-loss-free load balancing (DeepSeek-V3): nudge the selection bias
        # toward under-used experts each training step. Inference is a no-op.
        self.bias_update_rate = 1e-3

        self.routed_experts = nn.ModuleList(
            [Expert(cfg.dim, cfg.expert_dim) for _ in range(cfg.n_experts)]
        )
        self.shared_experts = nn.ModuleList(
            [
                Expert(cfg.dim, cfg.expert_dim * cfg.n_experts_per_tok)
                for _ in range(self.n_shared)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        flat = x.view(B * T, D)

        logits = self.router(flat)
        scores = F.softmax(logits, dim=-1)
        _, topk_idx = (logits + self.router_bias).topk(self.topk, dim=-1)
        topk_scores = scores.gather(-1, topk_idx)
        topk_scores = topk_scores / topk_scores.sum(dim=-1, keepdim=True)

        if self.training:
            with torch.no_grad():
                counts = torch.bincount(
                    topk_idx.reshape(-1), minlength=self.n_experts
                ).to(self.router_bias.dtype)
                load = counts / counts.sum().clamp(min=1)
                self.router_bias += self.bias_update_rate * (
                    1.0 / self.n_experts - load
                )

        out = torch.zeros_like(flat)
        for i in range(self.topk):
            expert_ids = topk_idx[:, i]
            token_scores = topk_scores[:, i].unsqueeze(-1)
            for eid in range(self.n_experts):
                mask = expert_ids == eid
                if not mask.any():
                    continue
                out[mask] += token_scores[mask] * self.routed_experts[eid](flat[mask])

        for shared in self.shared_experts:
            out = out + shared(flat)

        return out.view(B, T, D)
