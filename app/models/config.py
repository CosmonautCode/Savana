"""Pydantic base models for section-level configuration.

Fields use UPPER_CASE by convention: these are settings values, not
runtime attributes. Every field is overridable via environment variable
(`SAVANA_<SECTION>__<FIELD>`); pydantic-settings resolves the env-var
name case-insensitively.

Defaults are tuned for a local single-GPU workflow at the 75m variant on
an 8 GB card. Smaller variants can push MICRO_BATCH higher; 250m+ needs
it dropped and GRAD_ACCUM raised to keep the effective batch stable.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel

SizeName = Literal["7m", "15m", "75m", "100m", "250m", "500m", "750m", "1b"]
DataSource = Literal["wikipedia", "fineweb_edu"]


class DataConfig(BaseModel):
    """Tokenizer choice and dataset identifiers used by the prep stage."""

    SOURCE: DataSource = "wikipedia"
    TOKENIZER_ID: str = "gpt2"

    WIKIPEDIA_ID: str = "wikimedia/wikipedia"
    WIKIPEDIA_CONFIG: str = "20231101.simple"

    FINEWEB_EDU_ID: str = "HuggingFaceFW/fineweb-edu"
    FINEWEB_EDU_NAME: str = "sample-10BT"
    FINEWEB_EDU_TARGET_TOKENS: int = 500_000_000

    ALPACA_ID: str = "yahma/alpaca-cleaned"

    TRAIN_BIN: str = "train.bin"
    VAL_BIN: str = "val.bin"
    SFT_TRAIN_FILE: str = "sft_train.jsonl"
    SFT_VAL_FILE: str = "sft_val.jsonl"

    VAL_FRACTION: float = 0.01
    SFT_VAL_FRACTION: float = 0.02
    SFT_MAX_LEN: int = 512
    PREP_BATCH_SIZE: int = 500
    SEED: int = 1337


class TrainConfig(BaseModel):
    """Pretraining loop hyperparameters."""

    SEQ_LEN: int = 512
    MICRO_BATCH: int = 8
    GRAD_ACCUM: int = 2
    LEARNING_RATE: float = 3e-4
    MIN_LR: float = 3e-5
    WEIGHT_DECAY: float = 0.1
    BETA1: float = 0.9
    BETA2: float = 0.95
    GRAD_CLIP: float = 1.0
    WARMUP_STEPS: int = 200
    TOTAL_STEPS: int = 20_000
    EVAL_EVERY: int = 1_000
    LOG_EVERY: int = 50
    CKPT_EVERY: int = 2_000
    EVAL_BATCHES: int = 10
    KEEP_LAST_CKPTS: int = 3
    SEED: int = 1337
    SAMPLE_PROMPT: str = "Once upon a time"


class SFTConfig(BaseModel):
    """Supervised fine-tuning hyperparameters."""

    SEQ_LEN: int = 512
    MICRO_BATCH: int = 8
    GRAD_ACCUM: int = 1
    LEARNING_RATE: float = 1e-5
    MIN_LR: float = 1e-6
    WEIGHT_DECAY: float = 0.0
    BETA1: float = 0.9
    BETA2: float = 0.95
    GRAD_CLIP: float = 1.0
    WARMUP_STEPS: int = 50
    TOTAL_STEPS: int = 2_000
    EVAL_EVERY: int = 400
    LOG_EVERY: int = 50
    CKPT_EVERY: int = 1_000
    EVAL_BATCHES: int = 10
    KEEP_LAST_CKPTS: int = 3
    SEED: int = 1337
    EVAL_PROMPT: str = "What is the capital of France?"


class ChatConfig(BaseModel):
    """Chat REPL defaults."""

    USE_SFT_CHECKPOINT: bool = True
    N_LOOPS: int = 6
    MAX_NEW_TOKENS: int = 120
    TEMPERATURE: float = 0.8
    TOP_K: int = 40
    USE_CHAT_TEMPLATE: bool = True


class PathsConfig(BaseModel):
    """Root paths the app reads and writes to."""

    DATA_DIR: Path = Path("data")
    MODELS_DIR: Path = Path("models")
