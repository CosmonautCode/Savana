"""Central application settings.

All tunable values for training, fine-tuning, chat, and data preparation
compose here from the section base models in `app/models/config.py`.
Every other module reads from `get_settings()` rather than calling
`os.environ.get(...)` directly.

Override any field via environment variable: nested fields use a double
underscore between the section name and field name. For example
`SAVANA_TRAIN__SEQ_LEN=1024` sets `AppSettings.TRAIN.SEQ_LEN`. The
resolver is case-insensitive.

The model architecture itself is selected by the top-level `SIZE` field
(`7m`, `15m`, `75m`, `100m`, `250m`, `500m`, `750m`, `1b`). Architecture
specifics live in `app/model_service/variants/registry.py` and ship
inside each checkpoint.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.models.config import (
    ChatConfig,
    DataConfig,
    DataSource,
    PathsConfig,
    SFTConfig,
    SizeName,
    TrainConfig,
)

__all__ = [
    "AppSettings",
    "DataSource",
    "SizeName",
    "get_settings",
    "reset_settings",
]


class AppSettings(BaseSettings):
    """Top-level settings object. Use `get_settings()` to access it."""

    model_config = SettingsConfigDict(
        env_prefix="SAVANA_",
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
        case_sensitive=False,
        protected_namespaces=(),
    )

    SIZE: SizeName = "75m"

    DATA: DataConfig = Field(default_factory=DataConfig)
    TRAIN: TrainConfig = Field(default_factory=TrainConfig)
    SFT: SFTConfig = Field(default_factory=SFTConfig)
    CHAT: ChatConfig = Field(default_factory=ChatConfig)
    PATHS: PathsConfig = Field(default_factory=PathsConfig)

    def model_dir(self) -> Path:
        """Root directory for a size's checkpoints, e.g. `models/75m/`."""
        return self.PATHS.MODELS_DIR / self.SIZE

    def pretrain_dir(self) -> Path:
        """Where pretraining checkpoints for this size are written."""
        return self.model_dir() / "pretrain"

    def sft_dir(self) -> Path:
        """Where SFT checkpoints for this size are written."""
        return self.model_dir() / "sft"

    def data_subdir(self) -> Path:
        """Per-dataset subdirectory under `data/`."""
        return self.PATHS.DATA_DIR / self.DATA.SOURCE


_cached: AppSettings | None = None


def get_settings() -> AppSettings:
    """Return a process-wide cached AppSettings instance."""
    global _cached
    if _cached is None:
        _cached = AppSettings()
    return _cached


def reset_settings() -> None:
    """Drop the cached settings. For tests."""
    global _cached
    _cached = None
