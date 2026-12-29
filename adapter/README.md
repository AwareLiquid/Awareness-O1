# O1-Qwen05-Adapter — Continued training checkpoint (26,900 steps)

Continuation of the MT-LNN residual adapter on frozen **Qwen/Qwen2.5-0.5B-Instruct**
(`AwareLiquid/O1-Qwen05-Adapter`). Starts from the official
`llama_mt_adapter_000500.pt` and trains **26,400 additional optimizer steps**
(≈ 216.3M tokens) on `wikitext-2-raw-v1` train.

## Result

| Model | WikiText-2 validation PPL (seq 512, 264,192 tokens) |
|---|---:|
| Frozen base `Qwen2.5-0.5B-Instruct` | 20.7484 |
| Original adapter — 500 steps | 15.5323 |
| **This checkpoint — 26,900 steps** | **14.0843** |

- vs base: **−32.1% PPL**
- vs original 500-step adapter: **−9.3% PPL**
- Best during run: total step **26,900** (26,900 = original 500 + 26,400 additional
  optimizer steps; total tokens trained ≈ 26,400 × 16 × 512 = 216,268,800).
- Training reported 14.0841 at step 26,900; a separate reload/re-evaluation of the
  exported file on RTX 4080 bf16 measured **14.0843**.
- PPL curve: 15.53 (500) → 14.50 (2,500) → 14.29 (5,000) → 14.20 (10,500) →
  14.12 (20,500) → **14.084 (26,900)** → 14.086 (27,150, stopped).

## Training recipe

| Item | Value |
|---|---|
| Base model | `Qwen/Qwen2.5-0.5B-Instruct` (frozen) |
| Adapter | `MTResidualAdapter` at layers 3, 7, 11, 15, 19, 23 — 12,421,926 trainable params (2.45%) |
| Dataset | `Salesforce/wikitext`, `wikitext-2-raw-v1`, train split (local parquet) |
| Sequence length | 512 |
| Batch × grad_accum | 4 × 4 (effective 16 sequences = 8,192 tokens/optimizer step) |
| LR | 1e-4, warmup 50 steps, cosine decay to 10% |
| Weight decay / clip | 0.01 / 1.0 |
| Precision | bfloat16 (RTX 4080, torch 2.9.1+cu128) |
| Started from | `llama_mt_adapter_000500.pt` |

## Files

| File | Description |
|---|---|
| `llama_mt_adapter_026900.pt` | Best adapter checkpoint (23.74 MB), sha256 `56f42b5445ce36d808197321de6abdc15c674575bff727814d5862ff1e7e395d` |
| `eval_report.json` | Full config + metrics + hashes |
| `metrics.jsonl` | Validation PPL every 250 optimizer steps |
| `train.log` | Full training log |
| `train_qwen_adapter_continue.py` | Continuation training script (in GitHub repo `AwareLiquid/Awareness-O1`, `adapter/`) |

## Usage

Checkpoint format is identical to the original adapter checkpoints
(`{"step", "model", "state_dict", "args"}`); load with the O1 repo helpers:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from mt_lnn.llama_adapter import attach_adapters_from_checkpoint, load_adapter_state

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", dtype="auto")
ckpt = torch.load("llama_mt_adapter_026900.pt", map_location="cpu", weights_only=False)
attach_adapters_from_checkpoint(model, ckpt)   # reconstructs the 6 adapters
load_adapter_state(model, "llama_mt_adapter_026900.pt")
```

## Honest notes

- Adapter training **improves** WikiText-2 validation PPL over the frozen base
  (20.75 → 14.08) under this exact chunking protocol; this measures language
  modelling adaptation, not instruction-following / chat quality.
- Gains flatten after ~20k total steps: 14.100 (23.4k) → 14.084 (26.9k).
- No long-context / needle-in-a-haystack claim is made for this checkpoint.
