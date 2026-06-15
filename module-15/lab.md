# Lab 15 — Anvil, end to end: one run from data to a published v1.0

**Goal:** chain the whole course into a single reproducible run — SFT → (optional DPO/GRPO) → merge →
base-vs-fine-tuned eval — with `anvil/pipeline.py`, then merge → quantize → smoke-serve → publish and
release `anvil-qwen3-4b-toolcalling` v1.0.

**You'll see:** the orchestrator print the stages it ran, the path to the deploy-ready merged model, and
the base-vs-fine-tuned eval — the exact table that ships in the final model card. The offline smoke test
re-plays the same code on the tiny fixture in two steps per stage, with no GPU and no network.

**Observable result (free T4 path, GRPO off):**

```bash
uv run --env-file .env python -m anvil.pipeline
```

```text
Anvil pipeline complete. Stages: ['sft', 'dpo']
Final model: outputs/anvil/merged
Eval (base vs fine-tuned): {'base': {'valid_json': 0.04, 'fn_acc': 0.05, 'arg_match': 0.02, ...},
                            'finetuned': {'valid_json': 0.96, 'fn_acc': 0.92, 'arg_match': 0.86, ...}}
```

(Numbers are illustrative — measure your own. `finetuned` should beat `base` on all three task metrics;
the merged model dir should contain a `config.json`.)

A `make anvil` convenience target simply wraps that command (`make anvil` → `uv run python -m
anvil.pipeline`; `make anvil-grpo` adds the 💸 GRPO stage). The command above is the source of truth.

---

## Step 1 — Setup

Open the notebook on **Colab/Kaggle (T4)** or clone the repo. The repo uses **one shared root venv +
`pyproject.toml` + `uv.lock`** (Python 3.12); the locked core (`trl==1.6.0`, `transformers==5.12.0`,
`peft==0.19.1`, `datasets==5.0.0`, `accelerate==1.14.0`) is all the **offline** path needs:

```bash
uv venv --python 3.12
uv sync                                   # installs the locked core
cp module-15/.env.example module-15/.env  # put your HF_TOKEN in it (never commit .env)
```

For a **real GPU run** (a free Colab/Kaggle T4, or a rented A100 for GRPO), layer the GPU-only tooling
per the `pyproject.toml` comments — these manage their own torch/trl pins, so they're installed per
runtime, not co-locked:

```bash
pip install bitsandbytes==0.49.2     # QLoRA 4-bit (CUDA only)            — Module 5
pip install unsloth==2026.6.7        # optional accelerator (CUDA only)   — Module 6
pip install vllm==0.23.0             # fast GRPO rollouts (use_vllm=True)  — Module 10/13
# GGUF: a llama.cpp checkout (convert_hf_to_gguf.py + llama-quantize)     — Module 12
```

Confirm the GPU before training: `python -c "import torch; print(torch.cuda.get_device_name())"`.

## Step 2 — The orchestrator (`anvil/pipeline.py`, the only new code)

`run_pipeline(...)` calls the **frozen** functions of `anvil/` in canonical order — it orchestrates,
it re-implements nothing:

```python
def run_pipeline(*, tier="qlora", stages=("sft", "dpo"), data_limit=None,
                 eval_limit=100, eval_max_new_tokens=128, output_root="outputs/anvil",
                 **train_overrides) -> dict:
    train_sft(tier=tier, use_lora=True, ..., output_dir=sft_dir, **train_overrides)   # M3/M5
    adapter = sft_dir
    if "dpo" in stages:
        train_dpo(tier=tier, use_lora=True, ..., output_dir=dpo_dir, **train_overrides)  # M8
        adapter = dpo_dir
    if "grpo" in stages:
        train_grpo(tier=tier, use_lora=True, ...)                                       # M10 💸
        adapter = grpo_dir
    merge.merge_adapter(adapter, merged_dir, base_tier=tier)                            # M11/M12
    base, tokenizer = config.get_model_and_tokenizer("full" if tier == "qlora" else tier)
    tuned = AutoModelForCausalLM.from_pretrained(merged_dir, local_files_only=True)
    summary["eval"] = ev.compare_base_vs_finetuned(base, tuned, tokenizer, eval_rows, ...)  # M7
    return summary
```

Each stage hands its adapter to the next; the **last** adapter is merged into deploy-ready weights.
Seeds are fixed (`seed=0` in every config in `config.py`), so the run is reproducible (F14).

## Step 3 — Run the minimal pipeline on a free T4 (SFT → DPO → merge → eval)

```bash
uv run --env-file .env python -m anvil.pipeline    # default stages: ("sft", "dpo")
```

This trains a small but real Anvil with QLoRA, DPO-aligns it, merges the DPO adapter into full-precision
weights, and prints the base-vs-fine-tuned table. To include GRPO (heavy — 💸 rented-GPU path), add it to
the stages from Python:

```python
from anvil.pipeline import run_pipeline
summary = run_pipeline(tier="qlora", stages=("sft", "dpo", "grpo"))
print(summary["stages"], summary["model_dir"], summary["eval"])
```

## Step 4 — Re-evaluate after every stage (the core discipline)

The pipeline calls `eval.compare_base_vs_finetuned` after the model is merged, returning
`{valid_json, fn_acc, arg_match, abstention, n}` for base and fine-tuned. To build the *full* re-eval
gate — base / +SFT / +DPO / +GRPO / merged / quantized — run `compare_base_vs_finetuned` against each
intermediate checkpoint and read the **anti-forgetting probe** too:

```python
from anvil import eval as ev
print(ev.anti_forgetting_probe(model, tokenizer))   # general ability didn't collapse?
```

Keep a stage only if the task metric rises **and** anti-forgetting holds. A stage that drops `valid_json`
below the previous stage is a regression — review it before keeping it (lower DPO `beta`, fewer GRPO
steps), don't ship it silently.

## Step 5 — Merge → quantize → serve (smoke)

`merge.merge_adapter` folds the adapter into a **full-precision** base (never the 4-bit one), then —
and only then — quantize for inference:

```python
from anvil import merge, quantize, serve
merge.merge_adapter("outputs/anvil/dpo", "outputs/anvil/merged", base_tier="qlora")  # FIRST
gguf = quantize.to_gguf("outputs/anvil/merged", "outputs/anvil/gguf", quant_type="q4_k_m")  # THEN
modelfile = serve.ollama_modelfile(gguf)   # smoke: prove the GGUF still answers (M13)
```

GGUF conversion needs a llama.cpp checkout; the smoke-serve is a minimal local call, not a benchmark
(Module 13 owns the benchmark).

## Step 6 — Publish + release v1.0

```python
from anvil import hub
card = hub.build_model_card("dupuis1212/anvil-qwen3-4b-toolcalling",
                            comparison=summary["eval"], stage="dpo")  # default pipeline ends on DPO; card carries base_model:, eval table, license
url = hub.push_model("outputs/anvil/merged", "dupuis1212/anvil-qwen3-4b-toolcalling", card=card)
print(url)   # https://huggingface.co/dupuis1212/anvil-qwen3-4b-toolcalling
```

`push_model` needs `HF_TOKEN` and is optional — the smoke test never pushes. The release repo is the
product name `anvil-qwen3-4b-toolcalling` (the per-stage `anvil-qwen3-4b-<stage>` repos from M14 stay
valid). Tag it **v1.0** on the Hub.

## Step 7 — Prove it offline (no GPU, no network)

```bash
uv run pytest module-15/tests/
```

`smoke_test.py` runs the real `run_pipeline` on the tiny in-repo Qwen3 fixture (`tier="tiny"`, two steps
per stage, fixed seed), asserts every stage runs, that a deploy-ready merged model with a `config.json`
was written, and that the base-vs-fine-tuned summary is well-formed. The Hub push and every CUDA path
(bitsandbytes 4-bit) are skipped cleanly without a GPU/token — green in CI (decision F14).

## Try it yourself

1. **Was GRPO worth it?** Turn on `stages=("sft", "dpo", "grpo")` on a rented GPU and compare the re-eval
   table *with vs without* GRPO. Put a dollar figure on the gain.
2. **Recover a capability with a merge.** Build a SLERP blend of an SFT checkpoint and a DPO checkpoint
   (`merge.write_mergekit_config([sft, dpo], "merge.yml", method="slerp")` then `run_mergekit`, M11),
   re-evaluate it, and add its row to the model card.

---

> Estimated cost: ~$0.00 / ~1.5–2 h on a free Colab/Kaggle T4 (June 2026 prices) for the default
> SFT → DPO → merge → eval → publish path. Adding the GRPO stage on a rented A100 is ~$1–$3 / ~30–60 min
> extra (June 2026 prices; see Module 1's GPU cost notes). The offline smoke test runs in seconds with
> `uv run pytest module-15/tests/`.
