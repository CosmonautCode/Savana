# 02. Install

## Requirements

- Python 3.10 to 3.13. `uv` picks a compatible interpreter automatically.
- CUDA-capable GPU recommended. CPU works but training will be impractically slow.
- `uv` installed and on PATH. See https://docs.astral.sh/uv/ for install instructions.

## Install

```powershell
uv sync
```

That installs:

- PyTorch with CUDA 12.4 (routed via `[tool.uv.sources]` in `pyproject.toml`).
- All runtime deps: `transformers`, `datasets`, `pydantic-settings`, `loguru`, `rich`.
- The `savana` console script (registered via `[project.scripts]`).
- Dev tools (`pytest`, `ruff`, `black`) via the PEP 735 `dev` dependency group.

Savana itself installs in editable mode, so edits under `app/` take effect on the next invocation.

## Verify

```powershell
uv run python -c "import torch; print('cuda:', torch.cuda.is_available())"
uv run savana info
```

The first should print `cuda: True`. The second prints the current size, resolved paths, and step targets from `app/config.py`.

Once the venv is active you can drop the `uv run` prefix and use `savana` directly.

## CUDA mismatch

If `cuda` prints `False`, your driver does not match the CUDA 12.4 wheels. Fix:

1. Open `pyproject.toml`.
2. In `[[tool.uv.index]]`, change the URL to your driver's CUDA version (e.g. `https://download.pytorch.org/whl/cu121`).
3. Rerun `uv sync`.

For a CPU-only install (CI, machines without a GPU), remove the `[tool.uv.sources]` block before running `uv sync`.

## Optional: Flash Attention 2

Faster GQA on 75m and above. Only worth building on Linux with a recent CUDA toolkit; the Windows build path is fragile.

```powershell
uv pip install flash-attn
```

Without it, GQA falls back to `torch.nn.functional.scaled_dot_product_attention`. Correct, just slower.

## Troubleshoot

- `uv sync` stalls on the PyTorch wheel: the CUDA index is 3+ GB. Give it time on the first run; subsequent syncs are cached.
- `savana` not found after install: run from inside the venv (`uv run savana ...`) or activate the venv.
- `ModelConfig` import errors: you have an older Python. Check `python --version`; needs 3.10+.
