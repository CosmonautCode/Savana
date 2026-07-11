"""Atomic checkpoint save / load.

A checkpoint is one .pt file: step, model state_dict, optimizer state_dict,
ModelConfig metadata, vocab size, tokenizer id. Filename convention is
`step_{step:07d}.pt` so lexicographic sort matches chronological order.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch
from loguru import logger

if TYPE_CHECKING:
    from app.model_service.config import ModelConfig

_CKPT_PREFIX = "step_"
_CKPT_SUFFIX = ".pt"


def _path(ckpt_dir: Path, step: int) -> Path:
    return ckpt_dir / f"{_CKPT_PREFIX}{step:07d}{_CKPT_SUFFIX}"


def list_ckpts(ckpt_dir: Path) -> list[Path]:
    """Return checkpoint paths sorted oldest -> newest. Empty if dir is missing."""
    if not ckpt_dir.is_dir():
        return []
    return sorted(
        p for p in ckpt_dir.iterdir()
        if p.name.startswith(_CKPT_PREFIX) and p.name.endswith(_CKPT_SUFFIX)
    )


def save_ckpt(
    ckpt_dir: Path,
    step: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    cfg: ModelConfig,
    vocab_size: int,
    tokenizer_id: str,
    keep_last: int = 3,
) -> Path:
    """Atomically write a checkpoint and prune older ones beyond `keep_last`."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    final_path = _path(ckpt_dir, step)
    tmp_path = final_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "step": step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "cfg": cfg,
            "vocab_size": vocab_size,
            "tokenizer_id": tokenizer_id,
        },
        tmp_path,
    )
    tmp_path.replace(final_path)

    # Always retain at least the checkpoint just written (keep_last <= 0 would
    # otherwise select the whole list for deletion).
    keep = max(keep_last, 1)
    for old in list_ckpts(ckpt_dir)[:-keep]:
        try:
            old.unlink()
        except OSError as exc:
            logger.warning(f"Could not prune {old}: {exc}")

    logger.success(f"Saved checkpoint -> {final_path}")
    return final_path


def load_latest(
    ckpt_dir: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
) -> int:
    """Load the newest checkpoint into model and optimizer. Returns step or 0."""
    ckpts = list_ckpts(ckpt_dir)
    if not ckpts:
        return 0
    latest = ckpts[-1]
    logger.info(f"Resuming from {latest}")
    from app.model_service.config import ModelConfig

    torch.serialization.add_safe_globals([ModelConfig])
    state = torch.load(latest, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    if optimizer is not None and "optimizer" in state:
        optimizer.load_state_dict(state["optimizer"])
    return int(state["step"])
