# 03. Workflow

Complete path from a fresh checkout to a chatting model. TUI first, headless CLI second.

## 1. Pick a size

Defaults to `75m`. See `04_variants.md` for the full sizing matrix. Override on the command line with `--size 250m` or in a `.env` file with `SAVANA_SIZE=250m`.

```powershell
uv run savana variants
```

## 2. TUI flow (default)

`uv run savana` opens the Rich menu. Everything is numbered picks, no free typing.

```powershell
uv run savana           # main menu: Chat, Train, Resume, Quit
uv run savana run       # same thing, explicit
uv run savana chat      # skip the menu, go straight to chat
```

The main menu shows any trained sizes already on disk and offers four choices:

1. Chat with a model.
2. Train a new model.
3. Resume training.
4. Quit.

Picking **Train** launches the wizard. It asks for size (numbered list from the registry), then stage (`Pretrain` or `SFT`), then shows a summary panel with the resolved plan (dataset, total steps, micro batch, grad accum, effective batch, learning rate, seq len). From the summary you can:

1. Start training.
2. Edit settings (opens a field submenu covering dataset, total steps, batch sizes, learning rate, seq len).
3. Cancel.

Picking **Resume** scans `models/{size}/{stage}/` for existing checkpoints and lets you continue the most recent run. Picking **Chat** loads `models/{size}/sft/` (or the pretrain checkpoint if `SAVANA_CHAT__USE_SFT_CHECKPOINT=false`).

Views live at `app/interface_service/views/`.

## 3. Headless CLI flow

Suitable for scripting, remote sessions, or reproducing an exact run.

```powershell
uv run savana prep                    # pretrain corpus (default: Simple English Wikipedia)
uv run savana prep-sft                # Alpaca instruction and response pairs
uv run savana train --size 75m        # pretrain
uv run savana sft --size 75m          # supervised fine-tune
uv run savana chat --size 75m         # interactive REPL
uv run savana info                    # print resolved config
uv run savana variants                # list registered sizes
```

For a larger, higher-quality pretrain corpus pass `--data fineweb_edu`:

```powershell
uv run savana prep --data fineweb_edu
```

FineWeb-Edu streams 500M tokens by default (settable via `SAVANA_DATA__FINEWEB_EDU_TARGET_TOKENS`). Use it for the `250m` variant and above; Wikipedia is enough for `15m` and `75m`.

## 4. Pretrain

```powershell
uv run savana train --size 75m
```

Writes checkpoints to `models/75m/pretrain/step_NNNNNNN.pt`. Resumes automatically if you Ctrl+C and restart.

For a `250m` run on an 8 GB GPU, reduce the per-step batch:

```powershell
$env:SAVANA_TRAIN__MICRO_BATCH = "2"
$env:SAVANA_TRAIN__GRAD_ACCUM = "8"
uv run savana train --size 250m
```

## 5. Supervised fine-tune

```powershell
uv run savana sft --size 75m
```

Loads the most recent pretrain checkpoint at `models/75m/pretrain/`, runs the SFT loop on Alpaca, and saves to `models/75m/sft/`. The pretrain checkpoints stay untouched.

## 6. Chat

```powershell
uv run savana chat --size 75m
```

Loads `models/75m/sft/` and starts an interactive REPL. Slash commands tune sampling on the fly:

| Command | Meaning |
|---|---|
| `/loops 12` | Recurrent loop depth at inference. Higher = deeper thinking. |
| `/temp 0.5` | Sampling temperature. Lower = more predictable. |
| `/topk 50` | Restrict sampling to the top-K logits. |
| `/tokens 200` | Max new tokens per turn. |
| `/raw` | Toggle the chat template (off = base completion). |
| `/info` | Print current sampling settings. |
| `/quit` | Exit. |

To chat with the pretrain checkpoint instead of SFT:

```powershell
$env:SAVANA_CHAT__USE_SFT_CHECKPOINT = "false"
uv run savana chat --size 75m
```

## 7. Iterate

Switch sizes freely. `models/75m/` and `models/250m/` keep their own checkpoints. To delete a size you no longer need:

```powershell
Remove-Item -Recurse models\75m
```

## Where to read next

- `04_variants.md` for the sizing matrix, VRAM budgets, and time estimates.
