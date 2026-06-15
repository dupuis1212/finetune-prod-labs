# Module 15 — Capstone: Anvil, End to End

This module adds `anvil/pipeline.py`: one reproducible run that chains the whole course into a single
function — SFT → (optional DPO/GRPO) → merge → base-vs-fine-tuned eval — and, end to end, merge →
quantize (GGUF) → smoke-serve → `push_to_hub`, releasing **`anvil-qwen3-4b-toolcalling` v1.0**. It adds
*no new training method*: `pipeline.py` **orchestrates** the frozen functions of `anvil/` (data, SFT,
DPO, GRPO, eval, merge, quantize, serve, hub) in canonical order — it imports them, never re-implements
them. The point of the capstone is that the pipeline is one re-runnable thing with seeds fixed, and that
you **re-evaluate after every stage** (you never eval once). The only new files are `pipeline.py` and the
`Makefile`; everything else is the cumulative state from Modules 2–14.

## Key commands

Install: the repo uses **one shared root venv + `pyproject.toml` + `uv.lock`** (Python 3.12). The locked
core (`trl==1.6.0`, `transformers==5.12.0`, `peft==0.19.1`, `datasets==5.0.0`, `accelerate==1.14.0`) is
all the offline path needs. GPU/eval/serve tooling is installed **per runtime** (it manages its own
torch/trl pins — see the `pyproject.toml` comments), not co-locked:

```bash
uv venv --python 3.12
uv sync                                   # locked core (offline path)
cp module-15/.env.example module-15/.env  # add your HF_TOKEN (never commit .env)

# Real GPU run only (CUDA), per pyproject comments:
pip install bitsandbytes==0.49.2          # QLoRA 4-bit (M5)
pip install unsloth==2026.6.7             # optional accelerator (M6)
pip install vllm==0.23.0                  # fast GRPO rollouts / serving (M10/M13)
# GGUF needs a llama.cpp checkout (convert_hf_to_gguf.py + llama-quantize) — M12
```

Run the whole pipeline (needs a CUDA GPU — a free T4 for the default SFT → DPO path):

```bash
uv run --env-file .env python -m anvil.pipeline   # default stages: ("sft", "dpo")
# make anvil        # convenience wrapper for the line above
# make anvil-grpo   # adds the 💸 GRPO stage (rented-GPU path)
```

It prints the stages run, the deploy-ready merged model dir, and the base-vs-fine-tuned eval table that
ships in the model card. The Hub push (`anvil.hub.push_model`) is optional and needs `HF_TOKEN`.

## Run the offline tests

The smoke test runs the **real** `run_pipeline` on the tiny in-repo Qwen3 fixture (`tier="tiny"`, two
steps per stage, fixed seed) and asserts every stage runs and a merged model is written — **no GPU, no
network**, deterministic:

```bash
uv run pytest module-15/tests/
```

See [`lab.md`](./lab.md) for the full step-by-step write-up, the merge-before-quantize rule, how to
release v1.0, and the honest total cost.
