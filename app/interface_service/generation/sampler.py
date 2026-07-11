"""Generation wrapper: encode prompt, call model.generate, decode output."""

from __future__ import annotations

from contextlib import nullcontext

import torch

from app.model_service.loading import LoadedModel


def generate_text(
    loaded: LoadedModel,
    prompt: str,
    n_loops: int,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    autocast: bool = True,
) -> str:
    """Generate a continuation of `prompt`. Returns the full decoded text."""
    ids = loaded.tokenizer.encode(prompt)
    x = torch.tensor([ids], dtype=torch.long, device=loaded.device)

    ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if (autocast and loaded.device.type == "cuda")
        else nullcontext()
    )
    with ctx:
        out = loaded.model.generate(
            x,
            max_new_tokens=max_new_tokens,
            n_loops=n_loops,
            temperature=temperature,
            top_k=top_k,
            eos_token_id=loaded.tokenizer.eos_token_id,
        )
    return loaded.tokenizer.decode(out[0].tolist())
