"""Pretraining loop for an Savana model.

Reads all configuration from AppSettings, holds no hidden state, and is
safe to construct once and call `.run()`. Auto-resumes from the latest
checkpoint in `settings.pretrain_dir()`.
"""

from __future__ import annotations

import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn
from loguru import logger

from app.config import AppSettings
from app.model_service import ModelService
from app.training_service.batching import load_bin, sample_window
from app.training_service.checkpointing import load_latest, save_ckpt
from app.training_service.loss import next_token_loss
from app.training_service.optimization import cosine_with_warmup


class PretrainTrainer:
    """Pretrain an Savana model from scratch."""

    def __init__(self, settings: AppSettings):
        self.settings = settings
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type != "cuda":
            logger.warning("No CUDA detected. Training on CPU will be far too slow.")

        torch.manual_seed(settings.TRAIN.SEED)
        np.random.seed(settings.TRAIN.SEED)

        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

        self.model, self.tokenizer, self.cfg = ModelService(settings).build_model()
        self.model = self.model.to(self.device)
        self.vocab_size = self.tokenizer.vocab_size
        cfg = self.cfg
        logger.info(
            f"Model: {self.model.num_parameters() / 1e6:.1f}M params "
            f"| size {settings.SIZE} | dim {cfg.dim} "
            f"| loops {cfg.max_loop_iters} | seq {settings.TRAIN.SEQ_LEN}"
        )

        # Weight-decay only 2-D matrices; leave norms/biases (1-D) undecayed.
        decay, no_decay = [], []
        for p in self.model.parameters():
            if not p.requires_grad:
                continue
            (decay if p.dim() >= 2 else no_decay).append(p)
        self.optimizer = torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": settings.TRAIN.WEIGHT_DECAY},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=settings.TRAIN.LEARNING_RATE,
            betas=(settings.TRAIN.BETA1, settings.TRAIN.BETA2),
            fused=(self.device.type == "cuda"),
        )

        self.ckpt_dir = settings.pretrain_dir()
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
        train_path = data_dir / s.DATA.TRAIN_BIN
        val_path = data_dir / s.DATA.VAL_BIN
        if not (train_path.exists() and val_path.exists()):
            raise FileNotFoundError(
                f"Tokenized data not found at {data_dir}. "
                "Run `savana prep` first."
            )
        self.train_data = load_bin(train_path)
        self.val_data = load_bin(val_path)
        logger.info(
            f"Train tokens: {len(self.train_data):,} "
            f"| Val tokens: {len(self.val_data):,}"
        )

    def _train_step(self) -> tuple[torch.Tensor, torch.Tensor]:
        s = self.settings.TRAIN
        self.optimizer.zero_grad(set_to_none=True)
        loss_accum = torch.zeros((), device=self.device)
        for _ in range(s.GRAD_ACCUM):
            x = sample_window(self.train_data, s.MICRO_BATCH, s.SEQ_LEN, self.device)
            with self.amp_ctx:
                logits = self.model(x)
                loss = next_token_loss(logits, x, self.vocab_size)
                loss = loss / s.GRAD_ACCUM
            loss.backward()
            loss_accum += loss.detach()
        grad_norm = nn.utils.clip_grad_norm_(
            self.model.parameters(), max_norm=s.GRAD_CLIP
        )
        self.optimizer.step()
        return loss_accum, grad_norm

    @torch.no_grad()
    def evaluate(self) -> float:
        s = self.settings.TRAIN
        self.model.eval()
        losses: list[float] = []
        for _ in range(s.EVAL_BATCHES):
            x = sample_window(self.val_data, s.MICRO_BATCH, s.SEQ_LEN, self.device)
            with self.amp_ctx:
                logits = self.model(x)
                loss = next_token_loss(logits, x, self.vocab_size)
            losses.append(loss.item())
        self.model.train()
        return float(np.mean(losses))

    @torch.no_grad()
    def sample(self, prompt: str, n_loops: int) -> str:
        self.model.eval()
        ids = self.tokenizer.encode(prompt)
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        with self.amp_ctx:
            out = self.model.generate(
                x, max_new_tokens=80, n_loops=n_loops,
                temperature=0.8, top_k=40,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        self.model.train()
        return self.tokenizer.decode(out[0].tolist())

    def run(self) -> None:
        s = self.settings.TRAIN
        cfg = self.cfg
        step = self.start_step
        tps = s.MICRO_BATCH * s.GRAD_ACCUM * s.SEQ_LEN
        logger.info(
            f"Per step: {tps:,} tokens "
            f"| run total: ~{tps * s.TOTAL_STEPS / 1e6:.0f}M tokens"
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
                    f"step {step:6d}/{s.TOTAL_STEPS} | loss {loss.item():.4f} "
                    f"| gnorm {gnorm.item():.2f} | lr {g['lr']:.2e} "
                    f"| {tps * s.LOG_EVERY / dt / 1e3:.1f}k tok/s"
                )
                t0 = time.perf_counter()
            if step % s.EVAL_EVERY == 0:
                val = self.evaluate()
                logger.info(
                    f"=== step {step} val_loss {val:.4f} "
                    f"rho(A) {self.model.spectral_radius():.4f}"
                )
                if step % (s.EVAL_EVERY * 4) == 0:
                    text = self.sample(s.SAMPLE_PROMPT, cfg.max_loop_iters)
                    logger.info(f"   sample: {text!r}")
                t0 = time.perf_counter()
            if step % s.CKPT_EVERY == 0:
                self._save(step)

        if step % s.CKPT_EVERY != 0:
            self._save(step)
        logger.success("Pretraining complete.")

    def _save(self, step: int) -> None:
        save_ckpt(
            self.ckpt_dir, step, self.model, self.optimizer,
            self.cfg, self.vocab_size, self.settings.DATA.TOKENIZER_ID,
            keep_last=self.settings.TRAIN.KEEP_LAST_CKPTS,
        )
