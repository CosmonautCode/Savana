"""Next-token cross-entropy with the shift baked in.

LESSON LEARNED: a previous SFT trainer fed `cross_entropy(logits, labels)`
where labels were aligned 1:1 with the input tokens, not shifted. The
model learnt the identity function on response positions and emitted
whitespace forever at inference. This helper applies the shift internally
so the mistake cannot be reintroduced by callers.

Pretrain can pass `targets=input_ids` (same tensor): the internal shift
gives the standard next-token loss. SFT passes the -100-masked labels;
the shift gives `logits[t]` -> `labels[t+1]`.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

IGNORE_INDEX = -100


def next_token_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    vocab_size: int,
    ignore_index: int = IGNORE_INDEX,
) -> torch.Tensor:
    """Cross-entropy with logits[t] predicting targets[t+1]."""
    shift_logits = logits[:, :-1, :].contiguous()
    shift_targets = targets[:, 1:].contiguous()
    return F.cross_entropy(
        shift_logits.reshape(-1, vocab_size),
        shift_targets.reshape(-1),
        ignore_index=ignore_index,
    )
