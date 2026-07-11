"""Load a trained Savana checkpoint into a ready-to-generate model + tokenizer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from loguru import logger

from app.model_service.architecture import SavanaModel
from app.model_service.config import ModelConfig
from app.model_service.tokenization import SavanaTokenizer
from app.training_service.checkpointing import list_ckpts


@dataclass
class LoadedModel:
    """Model ready for generation plus the metadata needed to use it."""

    model: SavanaModel
    tokenizer: SavanaTokenizer
    cfg: ModelConfig
    device: torch.device
    step: int


def load_checkpoint(
    path: Path | str | None = None,
    ckpt_dir: Path | str | None = None,
    device: str | torch.device | None = None,
) -> LoadedModel:
    """Reconstruct an SavanaModel from a checkpoint.

    Pass either `path` (a specific .pt) or `ckpt_dir` (the newest one is used).
    """
    if path is None and ckpt_dir is None:
        raise ValueError("Pass either `path` or `ckpt_dir`.")
    if path is None:
        ckpts = list_ckpts(Path(ckpt_dir))
        if not ckpts:
            raise FileNotFoundError(f"No checkpoints found in {ckpt_dir}")
        path = ckpts[-1]
    path = Path(path)

    logger.info(f"Loading checkpoint: {path}")
    # ModelConfig is the only non-tensor payload; allow-list it so the load can
    # stay on the safe `weights_only=True` path instead of unpickling freely.
    torch.serialization.add_safe_globals([ModelConfig])
    state = torch.load(path, map_location="cpu", weights_only=True)
    cfg: ModelConfig = state["cfg"]
    tokenizer_id = state.get("tokenizer_id", "gpt2")

    device_obj = torch.device(
        device
        if device is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    model = SavanaModel(cfg)
    model.load_state_dict(state["model"])
    model.to(device_obj)
    model.eval()

    tokenizer = SavanaTokenizer(tokenizer_id)
    step = int(state.get("step", 0))
    logger.info(
        f"Loaded {model.num_parameters() / 1e6:.1f}M-param model "
        f"(step {step}) onto {device_obj}"
    )
    return LoadedModel(
        model=model, tokenizer=tokenizer, cfg=cfg, device=device_obj, step=step,
    )
