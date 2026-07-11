"""Memory-mapped token windows for pretraining."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def load_bin(path: Path | str) -> np.memmap:
    """Memory-map a uint16 token file. OS pages it in on demand."""
    return np.memmap(path, dtype=np.uint16, mode="r")


def sample_window(
    data: np.memmap,
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Sample `batch_size` random windows of length `seq_len`.

    Returns a single tensor of shape (B, seq_len). The trainer feeds this in
    as both input and target; `next_token_loss` shifts internally to align
    logits[t] with token t+1.
    """
    max_start = len(data) - seq_len - 1
    if max_start <= 0:
        raise ValueError(
            f"Dataset has {len(data):,} tokens but needs more than {seq_len + 1:,} "
            f"to sample a window (seq_len={seq_len}). Prepare more data or lower "
            "SEQ_LEN."
        )
    starts = np.random.randint(0, max_start, size=(batch_size,))
    x = np.stack([data[s : s + seq_len].astype(np.int64) for s in starts])
    return torch.from_numpy(x).to(device, non_blocking=True)
