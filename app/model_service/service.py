"""ModelService: facade for building models and tokenizers from settings."""

from __future__ import annotations

from app.config import AppSettings
from app.model_service.architecture import SavanaModel
from app.model_service.config import ModelConfig
from app.model_service.tokenization import SavanaTokenizer
from app.model_service.variants import get_variant, list_variants


class ModelService:
    """Build models and tokenizers using the current settings."""

    def __init__(self, settings: AppSettings):
        self.settings = settings

    def tokenizer(self) -> SavanaTokenizer:
        """Instantiate the tokenizer for `settings.DATA.TOKENIZER_ID`."""
        return SavanaTokenizer(self.settings.DATA.TOKENIZER_ID)

    def variant_config(self) -> ModelConfig:
        """ModelConfig for the current size with vocab and seq_len applied."""
        cfg = get_variant(self.settings.SIZE)
        cfg.vocab_size = self.tokenizer().vocab_size
        cfg.max_seq_len = max(cfg.max_seq_len, self.settings.TRAIN.SEQ_LEN)
        return cfg

    def build_model(self) -> tuple[SavanaModel, SavanaTokenizer, ModelConfig]:
        """Fresh model + matching tokenizer + the config used to build it."""
        tokenizer = self.tokenizer()
        cfg = get_variant(self.settings.SIZE)
        cfg.vocab_size = tokenizer.vocab_size
        cfg.max_seq_len = max(cfg.max_seq_len, self.settings.TRAIN.SEQ_LEN)
        return SavanaModel(cfg), tokenizer, cfg

    @staticmethod
    def list_sizes() -> list[str]:
        """All registered size labels."""
        return list_variants()
