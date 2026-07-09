"""Dataset preparation: Wikipedia, FineWeb-Edu, Alpaca, plus chat template."""

from pathlib import Path

from app.config import AppSettings
from app.model_service import SavanaTokenizer
from app.training_service.data.alpaca import (
    load_sft_jsonl,
    prepare_alpaca,
)
from app.training_service.data.chat_template import ChatTemplate
from app.training_service.data.fineweb import prepare_fineweb_edu
from app.training_service.data.wikipedia import prepare_wikipedia


def prepare_pretrain_corpus(settings: AppSettings, force: bool = False) -> tuple[Path, Path]:
    """Dispatch to the correct preparer based on settings.DATA.SOURCE."""
    tokenizer = SavanaTokenizer(settings.DATA.TOKENIZER_ID)
    data_dir = settings.data_subdir()

    if settings.DATA.SOURCE == "wikipedia":
        return prepare_wikipedia(
            data_dir=data_dir,
            tokenizer=tokenizer,
            hf_id=settings.DATA.WIKIPEDIA_ID,
            config=settings.DATA.WIKIPEDIA_CONFIG,
            train_filename=settings.DATA.TRAIN_BIN,
            val_filename=settings.DATA.VAL_BIN,
            val_fraction=settings.DATA.VAL_FRACTION,
            batch_size=settings.DATA.PREP_BATCH_SIZE,
            force=force,
        )
    if settings.DATA.SOURCE == "fineweb_edu":
        return prepare_fineweb_edu(
            data_dir=data_dir,
            tokenizer=tokenizer,
            hf_id=settings.DATA.FINEWEB_EDU_ID,
            name=settings.DATA.FINEWEB_EDU_NAME,
            target_tokens=settings.DATA.FINEWEB_EDU_TARGET_TOKENS,
            train_filename=settings.DATA.TRAIN_BIN,
            val_filename=settings.DATA.VAL_BIN,
            val_fraction=settings.DATA.VAL_FRACTION,
            batch_size=settings.DATA.PREP_BATCH_SIZE,
            force=force,
        )
    raise ValueError(f"Unknown data source: {settings.DATA.SOURCE!r}")


def prepare_sft_corpus(settings: AppSettings, force: bool = False) -> tuple[Path, Path]:
    """Prepare the Alpaca SFT corpus. Lives in the same data subdir as pretrain."""
    tokenizer = SavanaTokenizer(settings.DATA.TOKENIZER_ID)
    return prepare_alpaca(
        data_dir=settings.data_subdir(),
        tokenizer=tokenizer,
        hf_id=settings.DATA.ALPACA_ID,
        train_filename=settings.DATA.SFT_TRAIN_FILE,
        val_filename=settings.DATA.SFT_VAL_FILE,
        val_fraction=settings.DATA.SFT_VAL_FRACTION,
        max_len=settings.DATA.SFT_MAX_LEN,
        seed=settings.DATA.SEED,
        force=force,
    )


__all__ = [
    "ChatTemplate",
    "load_sft_jsonl",
    "prepare_alpaca",
    "prepare_fineweb_edu",
    "prepare_pretrain_corpus",
    "prepare_sft_corpus",
    "prepare_wikipedia",
]
