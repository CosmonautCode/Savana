# 04. Variants

Sizes selectable via `--size` or `SAVANA_SIZE`. Each variant is a function in `app/model_service/variants/registry.py` returning a `ModelConfig`. List them at any time with `uv run savana variants`.

| Size | Total params | dim | heads | KV heads | loops | attn | Fits in | Use for |
|---|---|---|---|---|---|---|---|---|
| `7m` | ~7M | 128 | 4 | 2 | 3 | GQA | any GPU | smoke tests only |
| `15m` | ~15M | 256 | 4 | 2 | 4 | GQA | any GPU / CPU | architecture debugging |
| `75m` | ~75M | 768 | 12 | 4 | 6 | GQA | 6-8 GB | local default on a 4070 |
| `100m` | ~100M | 896 | 14 | 2 | 6 | GQA | 8 GB | step up from 75m |
| `250m` | ~250M | 1024 | 16 | 4 | 8 | GQA | 7-8 GB tight | ambitious local run |
| `500m` | ~500M | 1280 | 16 | 4 | 10 | GQA | 16 GB+ | mid-range GPU |
| `750m` | ~750M | 1536 | 16 | 4 | 12 | GQA | 24 GB+ | high-end GPU |
| `1b` | ~1.1B | 2048 | 16 | 4 | 16 | MLA | 24 GB+ | high-end GPU, compressed KV |

Labels approximate total checkpoint params (embedding + transformer + MoE). The GPT-2 tokenizer's 50,257-token embedding alone is roughly 6.4M at `dim=128`, which is why the smallest entry is `7m` rather than `1m`. The recurrent block weight is shared across every loop iteration, so `max_loop_iters` adds compute without adding parameters.

## Storage per parameter

The training-resume checkpoint holds four tensors per parameter:

| Tensor | Precision | Bytes/param |
|---|---|---|
| Model weights | bf16 | 2 |
| Master weights | fp32 | 4 |
| AdamW `m` | fp32 | 4 |
| AdamW `v` | fp32 | 4 |
| **Training total** | | **~14** |
| Inference-only export | bf16 | **2** |

Multiply by the total-params column to estimate on-disk cost. MoE means only top-K experts fire per token; total stored weight is higher than active weight per forward pass.

## Parameters explained

Fields on `ModelConfig` (see `app/model_service/config.py`).

| Field | What it does |
|---|---|
| `vocab_size` | Tokenizer vocabulary size. Fixed at 50257 for GPT-2 BPE. |
| `dim` | Model hidden dimension. Width of every internal tensor. |
| `n_heads` | Number of query attention heads. |
| `n_kv_heads` | Number of K/V heads. With `n_kv_heads < n_heads` it is GQA. |
| `max_seq_len` | Maximum sequence length for RoPE precomputation. |
| `max_loop_iters` | Default recurrent loop depth at inference. |
| `prelude_layers` | Standard transformer blocks before the recurrent loop. |
| `coda_layers` | Standard transformer blocks after the recurrent loop. |
| `attn_type` | `gqa` or `mla` (multi-latent attention). |
| `kv_lora_rank` | MLA only. Latent rank for the compressed KV cache. |
| `q_lora_rank` | MLA only. Latent rank for the query projection. |
| `qk_rope_head_dim` | MLA only. Per-head RoPE dimension in Q/K. |
| `qk_nope_head_dim` | MLA only. Per-head non-RoPE dimension in Q/K. |
| `v_head_dim` | MLA only. Per-head dimension of the V projection. |
| `n_experts` | Routed expert FFNs in the recurrent block's MoE. |
| `n_shared_experts` | Always-active expert FFNs. |
| `n_experts_per_tok` | Routed top-K experts per token. |
| `expert_dim` | Hidden width inside each routed expert. |
| `act_threshold` | Cumulative halting probability to stop looping. |
| `rope_theta` | RoPE base frequency. Higher = slower frequency decay. |
| `lora_rank` | Rank of the per-loop LoRA adapter on the block output. |
| `dropout` | Dropout probability inside blocks. Zero by default. |

## Time budgets on a single 4070 (8 GB)

Pretrain assumes 20k steps, SFT 2k steps, both at the default `micro_batch=4`, `grad_accum=4`. Actual walltime varies with corpus, seq len, and I/O.

| Size | Pretrain | SFT | Notes |
|---|---|---|---|
| `7m` | minutes | minutes | smoke test only |
| `15m` | ~20-40 min | ~10 min | architecture debugging |
| `75m` | 3-7 h | 30-60 min | local default |
| `100m` | 4-8 h (estimate) | ~1 h (estimate) | tight on 8 GB |
| `250m` | 18-25 h | 3-5 h | multi-day |
| `500m` | does not fit on 8 GB | TBD | 16 GB+ needed |
| `750m` | does not fit on 8 GB | TBD | 24 GB+ needed |
| `1b` | does not fit on 8 GB | TBD | 24 GB+ needed |

Sizes coexist under `models/<size>/`. Switch by changing `--size` or `SAVANA_SIZE`; old checkpoints from smaller sizes stay intact.

## Where to read next

- `03_workflow.md` for the TUI and headless flows.
- `app/model_service/architecture/moe.py` for the mixture-of-experts routing that shapes `n_experts` and `expert_dim`.
- `app/model_service/architecture/recurrent.py` for what `max_loop_iters` and `act_threshold` actually do at inference.
