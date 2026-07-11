"""FineWeb-Edu preparation.

Streams the dataset (no full download) and stops once `target_tokens` have
been written. The 10BT sample is 27 GB on disk; streaming lets us take a
useful slice without grabbing the whole thing.

FineWeb-Edu is the recommended pretrain corpus for 250M+ models: web text
filtered for educational content, far more varied than Simple Wikipedia.
For 75M models Wikipedia is usually fine.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from datasets import load_dataset
from loguru import logger

from app.model_service import SavanaTokenizer


def prepare_fineweb_edu(
    data_dir: Path,
    tokenizer: SavanaTokenizer,
    hf_id: str,
    name: str,
    target_tokens: int,
    train_filename: str,
    val_filename: str,
    val_fraction: float,
    batch_size: int = 500,
    force: bool = False,
) -> tuple[Path, Path]:
    """Stream FineWeb-Edu and write train/val bin files until target reached."""
    data_dir.mkdir(parents=True, exist_ok=True)
    train_path = data_dir / train_filename
    val_path = data_dir / val_filename

    if not force and train_path.exists() and val_path.exists():
        logger.info(
            f"Already prepared at {data_dir}. Pass force=True to rebuild."
        )
        return train_path, val_path

    eot = tokenizer.eos_token_id
    if tokenizer.vocab_size >= 2**16:
        raise ValueError(
            f"uint16 token storage requires a vocab under 65536, but the "
            f"tokenizer vocab is {tokenizer.vocab_size}. Widen the bin dtype."
        )
    logger.info(f"Streaming {hf_id} ({name}), target {target_tokens:,} tokens")
    ds = load_dataset(hf_id, name=name, split="train", streaming=True)

    train_chunks: list[np.ndarray] = []
    val_chunks: list[np.ndarray] = []
    train_total = 0
    val_total = 0
    val_every = max(1, int(1 / val_fraction))

    buffer: list[str] = []
    doc_idx = 0
    for row in ds:
        if train_total + val_total >= target_tokens:
            break
        buffer.append(row["text"])
        if len(buffer) >= batch_size:
            doc_idx, train_total, val_total = _flush(
                tokenizer, buffer, eot, doc_idx, val_every,
                train_chunks, val_chunks, train_total, val_total,
            )
            buffer = []
            logger.info(
                f"  docs {doc_idx:>7,}  "
                f"(train {train_total:,} tok, val {val_total:,} tok)"
            )

    if buffer:
        doc_idx, train_total, val_total = _flush(
            tokenizer, buffer, eot, doc_idx, val_every,
            train_chunks, val_chunks, train_total, val_total,
        )

    _write_bin(train_chunks, train_path, "train")
    _write_bin(val_chunks, val_path, "val")
    return train_path, val_path


def _flush(
    tokenizer: SavanaTokenizer,
    texts: list[str],
    eot: int,
    start_idx: int,
    val_every: int,
    train_chunks: list[np.ndarray],
    val_chunks: list[np.ndarray],
    train_total: int,
    val_total: int,
) -> tuple[int, int, int]:
    encoded = tokenizer.encode_batch(texts)
    for j, ids in enumerate(encoded):
        arr = np.asarray(ids + [eot], dtype=np.uint16)
        if (start_idx + j) % val_every == 0:
            val_chunks.append(arr)
            val_total += len(arr)
        else:
            train_chunks.append(arr)
            train_total += len(arr)
    return start_idx + len(texts), train_total, val_total


def _write_bin(chunks: list[np.ndarray], path: Path, label: str) -> None:
    logger.info(f"Concatenating {len(chunks):,} {label} arrays")
    arr = np.concatenate(chunks)
    logger.info(f"Writing {arr.nbytes / 1e6:.1f} MB to {path}")
    arr.tofile(path)
    logger.success(f"Wrote {len(arr):,} {label} tokens -> {path}")
