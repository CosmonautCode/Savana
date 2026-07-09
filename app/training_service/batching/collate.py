"""Batch collation for SFT: pad variable-length records to a fixed seq_len."""

from __future__ import annotations

import numpy as np
import torch

from app.training_service.loss import IGNORE_INDEX


def collate_sft(
    examples: list[dict],
    seq_len: int,
    pad_token_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad input_ids (with EOS) and labels (with IGNORE_INDEX) to seq_len.

    Padding labels with IGNORE_INDEX makes cross-entropy skip those positions
    entirely.
    """
    batch_size = len(examples)
    input_batch = np.full((batch_size, seq_len), pad_token_id, dtype=np.int64)
    label_batch = np.full((batch_size, seq_len), IGNORE_INDEX, dtype=np.int64)
    for i, ex in enumerate(examples):
        ids = ex["input_ids"][:seq_len]
        lbl = ex["labels"][:seq_len]
        input_batch[i, : len(ids)] = ids
        label_batch[i, : len(lbl)] = lbl
    x = torch.from_numpy(input_batch).to(device, non_blocking=True)
    y = torch.from_numpy(label_batch).to(device, non_blocking=True)
    return x, y
