# models/

Trained checkpoint storage. One folder per size variant, each split by training stage.

## Layout

```
models/
├── 7m/
│   ├── pretrain/     step_NNNNNNN.pt files from `savana train --size 7m`
│   └── sft/          step_NNNNNNN.pt files from `savana sft --size 7m`
├── 75m/
│   ├── pretrain/
│   └── sft/
├── 250m/
│   ├── pretrain/
│   └── sft/
└── 1b/
    ├── pretrain/
    └── sft/
```

The paths come from `AppSettings.pretrain_dir()` and `AppSettings.sft_dir()` in `app/config.py`. They derive from `paths.models_dir / size / stage`, so changing `SAVANA_PATHS__MODELS_DIR` or `SAVANA_SIZE` automatically routes writes to the right folder.

## Checkpoint format

Each `step_NNNNNNN.pt` is a single torch save containing:

| key | type | what |
|---|---|---|
| `step` | int | global step number |
| `model` | dict | model state_dict |
| `optimizer` | dict | AdamW state_dict (for resume) |
| `cfg` | ModelConfig | architecture spec, pickled in so the model can be reconstructed |
| `vocab_size` | int | tokenizer vocab at training time |
| `tokenizer_id` | str | HuggingFace tokenizer id used during training |

Filename uses `step_{step:07d}.pt` so lexicographic sort matches chronological order.

## Auto-resume

Trainers call `load_latest(ckpt_dir, model, optimizer)` on startup. If the directory has any checkpoints, the newest is loaded and training resumes from that step. Otherwise the model starts fresh from step 0.

## SFT base selection

SFT loads its starting weights from `models/{size}/pretrain/` (the latest checkpoint) and writes to `models/{size}/sft/`. Switching `--size 75m` to `--size 250m` automatically uses the matching pretrain base.

## Pruning

`save_ckpt` keeps the last `keep_last_ckpts` files (default 3) and deletes older ones. Adjust via `SAVANA_TRAIN__KEEP_LAST_CKPTS` or `SAVANA_SFT__KEEP_LAST_CKPTS`.

## Gitignored

`.pt` files are large (hundreds of MB to multiple GB). The folder structure is kept via `.gitkeep` markers; the binaries are excluded from git.
