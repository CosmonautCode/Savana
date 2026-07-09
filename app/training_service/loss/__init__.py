"""Loss functions for pretraining and SFT."""

from app.training_service.loss.next_token import IGNORE_INDEX, next_token_loss

__all__ = ["IGNORE_INDEX", "next_token_loss"]
