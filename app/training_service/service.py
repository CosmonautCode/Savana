"""TrainingService: thin facade over PretrainTrainer and SFTTrainer.

Single entry point so main.py only ever talks to one service object for
both training phases.
"""

from __future__ import annotations

from app.config import AppSettings
from app.training_service.data import prepare_pretrain_corpus, prepare_sft_corpus
from app.training_service.pretrain import PretrainTrainer
from app.training_service.sft import SFTTrainer


class TrainingService:
    """Coordinates dataset prep, pretraining, and supervised fine-tuning."""

    def __init__(self, settings: AppSettings):
        self.settings = settings

    def prepare_pretrain(self, force: bool = False) -> None:
        """Tokenize the chosen pretrain corpus into bin files."""
        prepare_pretrain_corpus(self.settings, force=force)

    def prepare_sft(self, force: bool = False) -> None:
        """Tokenize the Alpaca SFT corpus into JSONL."""
        prepare_sft_corpus(self.settings, force=force)

    def pretrain(self) -> None:
        """Run pretraining to `train.TOTAL_STEPS`. Auto-resumes."""
        PretrainTrainer(self.settings).run()

    def sft(self) -> None:
        """Run supervised fine-tuning from the latest pretrain checkpoint."""
        SFTTrainer(self.settings).run()
