"""Simple English Wikipedia preparation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from datasets import load_dataset
from loguru import logger

from app.model_service import SavanaTokenizer


def prepare_wikipedia(
    data_dir: Path,
    tokenizer: SavanaTokenizer,
    hf_id: str,
    config: str,
    train_filename: str,
    val_filename: str,
    val_fraction: float,
    batch_size: int = 500,
    force: bool = False,
) -> tuple[Path, Path]:
    """Download Wikipedia and write train/val uint16 bin files."""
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
    logger.info(f"Downloading {hf_id} ({config})")
    ds = load_dataset(hf_id, config, split="train")
    n = len(ds)
    logger.info(f"Articles: {n:,}")

    train_chunks: list[np.ndarray] = []
    val_chunks: list[np.ndarray] = []
    train_total = 0
    val_total = 0
    val_every = max(1, int(1 / val_fraction))

    for i in range(0, n, batch_size):
        batch = ds[i : i + batch_size]
        joined = [f"{t}\n\n{body}" for t, body in zip(batch["title"], batch["text"])]
        encoded = tokenizer.encode_batch(joined)
        for j, ids in enumerate(encoded):
            arr = np.asarray(ids + [eot], dtype=np.uint16)
            if (i + j) % val_every == 0:
                val_chunks.append(arr)
                val_total += len(arr)
            else:
                train_chunks.append(arr)
                train_total += len(arr)
        if (i // batch_size) % 20 == 0:
            logger.info(
                f"  {i + len(batch['title']):>8,}/{n:,} articles "
                f"(train {train_total:,} tok, val {val_total:,} tok)"
            )

    _write_bin(train_chunks, train_path, "train")
    _write_bin(val_chunks, val_path, "val")
    return train_path, val_path


def _write_bin(chunks: list[np.ndarray], path: Path, label: str) -> None:
    logger.info(f"Concatenating {len(chunks):,} {label} arrays")
    arr = np.concatenate(chunks)
    logger.info(f"Writing {arr.nbytes / 1e6:.1f} MB to {path}")
    arr.tofile(path)
    logger.success(f"Wrote {len(arr):,} {label} tokens -> {path}")
