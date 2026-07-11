"""SFT loop: loads the latest pretrain checkpoint, fine-tunes on Alpaca,
saves to `settings.sft_dir()`. The shared `next_token_loss` shifts
internally so the SFT label-shift bug cannot be reintroduced here.
"""

from __future__ import annotations

import random
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn
from loguru import logger

from app.config import AppSettings
from app.training_service.batching import collate_sft
from app.training_service.checkpointing import load_latest, save_ckpt
from app.training_service.data import ChatTemplate, load_sft_jsonl
from app.training_service.loss import next_token_loss
from app.training_service.optimization import cosine_with_warmup


class SFTTrainer:
    """Fine-tune a pretrained Savana model on instruction/response pairs."""

    def __init__(self, settings: AppSettings):
        self.settings = settings
        if settings.SFT.SEQ_LEN < settings.DATA.SFT_MAX_LEN:
            raise ValueError(
                f"SFT.SEQ_LEN ({settings.SFT.SEQ_LEN}) must be >= "
                f"DATA.SFT_MAX_LEN ({settings.DATA.SFT_MAX_LEN}); otherwise the "
                "collator can truncate away the response and leave empty labels."
            )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type != "cuda":
            logger.warning("No CUDA detected. SFT on CPU will be slow.")

        torch.manual_seed(settings.SFT.SEED)
        np.random.seed(settings.SFT.SEED)
        self.rng = random.Random(settings.SFT.SEED)

        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

        # Lazy import: model_service.loading.checkpoint depends on
        # training_service.checkpointing, which lives below this module.
        # Deferring breaks the cycle without exposing the dep at module level.
        from app.model_service.loading import load_checkpoint

        loaded = load_checkpoint(
            ckpt_dir=settings.pretrain_dir(), device=self.device,
        )
        self.model = loaded.model
        self.tokenizer = loaded.tokenizer
        self.cfg = loaded.cfg
        self.vocab_size = self.tokenizer.vocab_size
        self.template = ChatTemplate()
        logger.info(
            f"SFT starting from pretrain step {loaded.step}, "
            f"{self.model.num_parameters() / 1e6:.1f}M params"
        )

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=settings.SFT.LEARNING_RATE,
            betas=(settings.SFT.BETA1, settings.SFT.BETA2),
            weight_decay=settings.SFT.WEIGHT_DECAY,
            fused=(self.device.type == "cuda"),
        )

        self.ckpt_dir = settings.sft_dir()
        self.start_step = load_latest(self.ckpt_dir, self.model, self.optimizer)

        self._load_data()

        self.amp_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
            if self.device.type == "cuda"
            else nullcontext()
        )

    def _load_data(self) -> None:
        s = self.settings
        data_dir = s.data_subdir()
        train_path = data_dir / s.DATA.SFT_TRAIN_FILE
        val_path = data_dir / s.DATA.SFT_VAL_FILE
        if not (train_path.exists() and val_path.exists()):
            raise FileNotFoundError(
                f"SFT data not found at {data_dir}. Run `savana prep-sft` first."
            )
        self.train_examples = load_sft_jsonl(train_path)
        self.val_examples = load_sft_jsonl(val_path)
        logger.info(
            f"SFT train: {len(self.train_examples):,} "
            f"| val: {len(self.val_examples):,}"
        )

    def _sample_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        examples = self.rng.sample(self.train_examples, batch_size)
        return collate_sft(
            examples, self.settings.SFT.SEQ_LEN,
            self.tokenizer.eos_token_id, self.device,
        )

    def _train_step(self) -> tuple[torch.Tensor, torch.Tensor]:
        s = self.settings.SFT
        self.optimizer.zero_grad(set_to_none=True)
        loss_accum = torch.zeros((), device=self.device)
        for _ in range(s.GRAD_ACCUM):
            x, y = self._sample_batch(s.MICRO_BATCH)
            with self.amp_ctx:
                logits = self.model(x)
                loss = next_token_loss(logits, y, self.vocab_size)
                loss = loss / s.GRAD_ACCUM
            loss.backward()
            loss_accum += loss.detach()
        gnorm = nn.utils.clip_grad_norm_(
            self.model.parameters(), max_norm=s.GRAD_CLIP
        )
        self.optimizer.step()
        return loss_accum, gnorm

    @torch.no_grad()
    def evaluate(self) -> float:
        s = self.settings.SFT
        self.model.eval()
        losses: list[float] = []
        n = min(s.EVAL_BATCHES, max(1, len(self.val_examples) // s.MICRO_BATCH))
        for i in range(n):
            chunk = self.val_examples[i * s.MICRO_BATCH : (i + 1) * s.MICRO_BATCH]
            if not chunk:
                break
            x, y = collate_sft(
                chunk, s.SEQ_LEN, self.tokenizer.eos_token_id, self.device,
            )
            with self.amp_ctx:
                logits = self.model(x)
                loss = next_token_loss(logits, y, self.vocab_size)
            losses.append(loss.item())
        self.model.train()
        return float(np.mean(losses)) if losses else float("nan")

    @torch.no_grad()
    def sample(self, instruction: str, n_loops: int) -> str:
        self.model.eval()
        prompt_text = self.template.format_prompt(instruction)
        ids = self.tokenizer.encode(prompt_text)
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        with self.amp_ctx:
            out = self.model.generate(
                x, max_new_tokens=80, n_loops=n_loops,
                temperature=0.8, top_k=40,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        self.model.train()
        full = self.tokenizer.decode(out[0].tolist())
        marker = self.template.assistant_prefix
        idx = full.rfind(marker)
        return full[idx + len(marker) :] if idx >= 0 else full

    def run(self) -> None:
        s = self.settings.SFT
        cfg = self.cfg
        step = self.start_step
        tps = s.MICRO_BATCH * s.GRAD_ACCUM * s.SEQ_LEN
        logger.info(
            f"SFT: {s.TOTAL_STEPS:,} steps | {tps:,} tokens/step "
            f"| ~{tps * s.TOTAL_STEPS / 1e6:.0f}M tokens total"
        )

        self.model.train()
        t0 = time.perf_counter()
        while step < s.TOTAL_STEPS:
            for g in self.optimizer.param_groups:
                g["lr"] = cosine_with_warmup(
                    step, s.WARMUP_STEPS, s.TOTAL_STEPS, s.LEARNING_RATE, s.MIN_LR
                )
            loss, gnorm = self._train_step()
            step += 1

            if step % s.LOG_EVERY == 0:
                dt = time.perf_counter() - t0
                logger.info(
                    f"sft step {step:5d}/{s.TOTAL_STEPS} | loss {loss.item():.4f} "
                    f"| gnorm {gnorm.item():.2f} | lr {g['lr']:.2e} "
                    f"| {tps * s.LOG_EVERY / dt / 1e3:.1f}k tok/s"
                )
                t0 = time.perf_counter()
            if step % s.EVAL_EVERY == 0:
                val = self.evaluate()
                logger.info(f"=== sft step {step} val_loss {val:.4f}")
                if step % (s.EVAL_EVERY * 4) == 0:
                    resp = self.sample(s.EVAL_PROMPT, cfg.max_loop_iters)
                    logger.info(f"   Q: {s.EVAL_PROMPT!r}")
                    logger.info(f"   A: {resp!r}")
                t0 = time.perf_counter()
            if step % s.CKPT_EVERY == 0:
                self._save(step)

        if step % s.CKPT_EVERY != 0:
            self._save(step)
        logger.success("SFT complete.")

    def _save(self, step: int) -> None:
        save_ckpt(
            self.ckpt_dir, step, self.model, self.optimizer,
            self.cfg, self.vocab_size, self.settings.DATA.TOKENIZER_ID,
            keep_last=self.settings.SFT.KEEP_LAST_CKPTS,
        )
