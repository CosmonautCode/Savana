"""Savana tokenizer: thin wrapper over HuggingFace AutoTokenizer."""

from __future__ import annotations

from transformers import AutoTokenizer


class SavanaTokenizer:
    """Encode, decode, and report vocab size and EOS."""

    def __init__(self, model_id: str = "gpt2"):
        self._tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model_id = model_id

    @property
    def vocab_size(self) -> int:
        # len() includes any added special tokens; vocab_size alone omits them,
        # which would under-size the model embedding for non-gpt2 tokenizers.
        return len(self._tokenizer)

    @property
    def eos_token_id(self) -> int:
        eos = self._tokenizer.eos_token_id
        if eos is None:
            raise ValueError(
                f"Tokenizer {self.model_id!r} has no eos_token_id; "
                "Savana uses it as a document separator."
            )
        return eos

    def encode(self, text: str) -> list[int]:
        return self._tokenizer.encode(text, add_special_tokens=False)

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return self._tokenizer(texts, add_special_tokens=False)["input_ids"]

    def decode(self, token_ids: list[int]) -> str:
        return self._tokenizer.decode(token_ids, skip_special_tokens=True)
