"""Alpaca-cleaned preparation for supervised fine-tuning.

Writes JSONL where each record carries pre-tokenized input_ids and labels.
Labels carry -100 (IGNORE_INDEX) on every prompt-side token so the loss
only flows through the assistant response.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from datasets import load_dataset
from loguru import logger

from app.model_service import SavanaTokenizer
from app.training_service.data.chat_template import ChatTemplate
from app.training_service.loss import IGNORE_INDEX


def prepare_alpaca(
    data_dir: Path,
    tokenizer: SavanaTokenizer,
    hf_id: str,
    train_filename: str,
    val_filename: str,
    val_fraction: float,
    max_len: int,
    seed: int,
    template: ChatTemplate | None = None,
    force: bool = False,
) -> tuple[Path, Path]:
    """Tokenize Alpaca pairs and write SFT-ready JSONL."""
    if template is None:
        template = ChatTemplate()

    data_dir.mkdir(parents=True, exist_ok=True)
    train_path = data_dir / train_filename
    val_path = data_dir / val_filename

    if not force and train_path.exists() and val_path.exists():
        logger.info("Already prepared. Pass force=True to rebuild.")
        return train_path, val_path

    logger.info(f"Downloading {hf_id}")
    ds = load_dataset(hf_id, split="train")
    n = len(ds)
    logger.info(f"Examples: {n:,}")

    rng = random.Random(seed)
    indices = list(range(n))
    rng.shuffle(indices)
    val_set = set(indices[: int(n * val_fraction)])

    eot = tokenizer.eos_token_id
    train_examples: list[dict] = []
    val_examples: list[dict] = []
    truncated = 0

    for i, row in enumerate(ds):
        prompt_text, response_text = template.split(
            row["instruction"], row["output"], extra_input=row.get("input", "")
        )
        prompt_ids = tokenizer.encode(prompt_text)
        response_ids = tokenizer.encode(response_text) + [eot]

        budget = max_len - len(prompt_ids)
        if budget <= 0:
            truncated += 1
            continue
        if len(response_ids) > budget:
            # Truncate the response text but keep the terminator, otherwise the
            # model never learns to stop on long answers.
            response_ids = response_ids[: budget - 1] + [eot]
            truncated += 1

        input_ids = prompt_ids + response_ids
        labels = [IGNORE_INDEX] * len(prompt_ids) + list(response_ids)
        record = {"input_ids": input_ids, "labels": labels}

        if i in val_set:
            val_examples.append(record)
        else:
            train_examples.append(record)

        if (i + 1) % 10000 == 0:
            logger.info(f"  {i + 1:>6,}/{n:,} processed")

    _write_jsonl(train_examples, train_path, "train")
    _write_jsonl(val_examples, val_path, "val")
    if truncated:
        logger.info(f"Truncated or skipped {truncated:,} long examples.")
    return train_path, val_path


def _write_jsonl(records: list[dict], path: Path, label: str) -> None:
    logger.info(f"Writing {len(records):,} {label} examples -> {path}")
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    logger.success(f"Wrote {path}")


def load_sft_jsonl(path: Path | str) -> list[dict]:
    """Load every record from an SFT JSONL into memory."""
    path = Path(path)
    out: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out
