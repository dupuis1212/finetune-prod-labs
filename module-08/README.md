# Module 8 — Align It: Preference Tuning with DPO

This module aligns Anvil with **DPO** (Direct Preference Optimization, [arXiv 2305.18290](https://arxiv.org/abs/2305.18290)). SFT taught Anvil the tool-call *format*; DPO teaches it to *prefer* the valid, concise call over a plausible-but-wrong one. You build `(prompt, chosen, rejected)` triples by degrading the gold call (wrong name / dropped args / verbose prose), add `anvil/train_dpo.py` (the **stable** `DPOTrainer` from top-level `trl`, starting from the SFT checkpoint with a frozen reference model that — in the LoRA/QLoRA path — is the adapter-disabled base, so no second model loads), tune `beta`, then re-run Module 7's `eval.py` to prove the DPO-vs-SFT gain. PPO is historical context only (`trl.experimental.ppo`); ORPO/KTO/SimPO are Module 9.

See [`lab.md`](./lab.md) for the step-by-step writeup.

## Key commands

```bash
# Train DPO from the SFT checkpoint (QLoRA, free T4) — calls train_dpo(tier="qlora", use_lora=True)
uv run --env-file .env python -m anvil.train_dpo

# Offline smoke tests — no GPU, no network (real 2-step DPOTrainer on the tiny fixture)
uv run pytest module-08/tests/
```

## Install

The repo uses **one shared root `pyproject.toml` + `uv.lock`** (`uv` from the repo root) for the core training stack — `trl==1.6.0`, `transformers==5.12.0`, `peft==0.19.1`, `datasets==5.0.0`, `accelerate==1.14.0`, `torch==2.12.0`. The **offline smoke tests need only that core** (they run on CPU with the tiny Qwen3 fixture).

GPU/eval/serve tooling is installed **per runtime**, not locked here (each manages its own conflicting torch/trl pins — see the comments in `pyproject.toml`). For this module's real run on a T4:

```bash
pip install bitsandbytes==0.49.2   # QLoRA 4-bit, CUDA only
```

## Run the offline tests

```bash
uv run pytest module-08/tests/
```

`tests/smoke_test.py` builds preference triples on the tiny fixture and runs a real 2-step `DPOTrainer` — verifying the pairs (`chosen != rejected`, the verbose-prose degradation mode present), the config (`beta`, `max_length`), and that DPO logs preference metrics. No GPU, no network. The CUDA-only QLoRA path is skipped cleanly when no GPU is present.
