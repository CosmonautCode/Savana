"""Walk `models/{size}/{stage}/` looking for resumable training runs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from app.config import AppSettings
from app.model_service import list_variants


@dataclass
class RunSummary:
    """A pretrain or sft run that has at least one checkpoint on disk."""

    size: str
    stage: str
    latest_step: int
    latest_path: Path
    ckpt_count: int


def _scan_stage(stage_dir: Path) -> tuple[int, int, Path | None]:
    if not stage_dir.is_dir():
        return 0, 0, None
    ckpts = sorted(stage_dir.glob("step_*.pt"))
    if not ckpts:
        return 0, 0, None
    latest = ckpts[-1]
    step = int(latest.stem.removeprefix("step_"))
    return step, len(ckpts), latest


def find_runs(settings: AppSettings) -> list[RunSummary]:
    """All pretrain + sft directories under `models/` that have checkpoints."""
    runs: list[RunSummary] = []
    models_dir = settings.PATHS.MODELS_DIR
    if not models_dir.exists():
        return runs
    for size_dir in sorted(models_dir.iterdir()):
        if not size_dir.is_dir() or size_dir.name not in list_variants():
            continue
        for stage in ("pretrain", "sft"):
            step, count, latest = _scan_stage(size_dir / stage)
            if latest is None:
                continue
            runs.append(RunSummary(
                size=size_dir.name, stage=stage,
                latest_step=step, latest_path=latest, ckpt_count=count,
            ))
    return runs
