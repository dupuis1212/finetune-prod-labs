# Module 3 — Your First Fine-Tune: SFT from Scratch

This module forges **Anvil v0**: it freezes `anvil/config.py` (the model/tokenizer factory — `get_model_and_tokenizer(tier)` and `sft_args(...)`, the single place every model choice lives) and adds `anvil/train_sft.py`, which fine-tunes `Qwen/Qwen3-4B-Base` with `SFTTrainer`/`SFTConfig` using the TRL v1 idioms (`processing_class`, `max_length`, dataset/length/loss fields on the config — never `tokenizer=` or `max_seq_length`). The result is a checkpoint that turns the base model's broken tool-call into a valid `<tool_call>`. See `lab.md` for the step-by-step walkthrough and the cost line. `anvil/data.py` (Module 2) is reused unchanged.

## Setup

The labs share **one root `pyproject.toml` + committed `uv.lock`** (installed with `uv sync` from the repo root). The locked core — `trl==1.6.0`, `transformers==5.12.0`, `peft==0.19.1`, `datasets==5.0.0`, `accelerate==1.14.0`, `torch==2.12.0` — is everything SFT needs and drives the offline tests. GPU/eval/serve tooling (`bitsandbytes`, `unsloth`, `lighteval`, `vllm`, `mergekit`, `gptqmodel`, …) is installed **per runtime**, not co-locked — see the comments in the root `pyproject.toml`. Module 3 needs none of those.

```bash
uv sync                                       # locked core (from repo root)
cp module-03/.env.example module-03/.env      # then set HF_TOKEN (never commit .env)
```

## Key commands

```bash
# Run the SFT on a T4 (Colab/Kaggle) — forges Anvil v0, saves to outputs/anvil-sft/
uv run --env-file .env python -m anvil.train_sft

# Run the offline smoke tests — CPU only, no GPU, no network, deterministic
uv run pytest module-03/tests/
```

`HF_TOKEN` (in `.env`) is required to download `Qwen/Qwen3-4B-Base`; the smoke tests use the bundled `tier="tiny"` fixture and need no token.
