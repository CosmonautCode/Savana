# 01. Overview

Savana trains a Recurrent-Depth Transformer small language model end to end on a single consumer GPU, then lets you chat with it. Everything is driven by one CLI (`savana`, registered by `uv sync`) and one settings file (`app/config.py`).

Pick a size (`7m`, `15m`, `75m`, `100m`, `250m`, `500m`, `750m`, `1b`), pick a pretrain corpus (`wikipedia` or `fineweb_edu`), and the CLI does the rest.

## Two ways in

- **Interactive TUI.** `uv run savana` opens a Rich menu with Chat, Train, Resume, and Quit. The train wizard walks you through size, corpus, step count, and confirms before launching. Best for a fresh checkout or exploratory work.
- **Headless CLI.** `uv run savana prep`, `train`, `sft`, `chat`, `info`, `variants`. Best for scripting, remote sessions, or reproducing a specific run.

## Repo layout

```
Savana/
├── app/
│   ├── config.py                 centralised pydantic-settings
│   ├── main.py                   CLI entry point (registered as `savana`)
│   ├── interface_service/        Rich TUI (menus, chat, train wizard)
│   │   ├── service.py
│   │   ├── commands/             slash-command parser for chat
│   │   ├── generation/           sampler used by the chat view
│   │   └── views/                theme, main_menu, chat, train_setup, ...
│   ├── model_service/            architecture, tokenizer, variants
│   │   ├── service.py            public facade (build_model, tokenizer)
│   │   ├── config.py             ModelConfig dataclass
│   │   ├── architecture/         nn.Module building blocks
│   │   ├── tokenization/         text to token ids
│   │   ├── loading/              checkpoint loading for inference
│   │   └── variants/             size registry (registry.py)
│   └── training_service/         pretraining, SFT, dataset prep
│       ├── service.py            TrainingService facade
│       ├── pretrain.py, sft.py   the two training loops
│       ├── data/                 wikipedia, fineweb, alpaca, chat template
│       ├── loss/                 next-token cross-entropy with shift
│       ├── optimization/         warmup + cosine schedule
│       ├── checkpointing/        save and resume
│       └── batching/             pretrain windows, SFT collator
├── docs/                         technical docs (this folder)
├── models/                       trained .pt files, one folder per size
└── data/                         tokenized corpora
```

## What you do, in order

1. `uv sync` to install everything (registers the `savana` command).
2. `uv run savana prep` to download and tokenize the pretrain corpus.
3. `uv run savana prep-sft` to download and tokenize Alpaca.
4. `uv run savana train --size 75m` to pretrain.
5. `uv run savana sft --size 75m` to instruction-tune.
6. `uv run savana chat --size 75m` to talk to it. Or just `uv run savana` and pick Chat.

Checkpoints save to `models/{size}/pretrain/` and `models/{size}/sft/`. Sizes coexist on disk; switch by changing `--size` or the `SAVANA_SIZE` env var.

## Where to read next

- `02_install.md` for install and CUDA verification.
- `03_workflow.md` for the full pretrain to chat flow with TUI and CLI options.
- `04_variants.md` for the size matrix, VRAM budgets, and time estimates.
