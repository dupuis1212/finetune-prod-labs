# Module 9 — The DPO Family: ORPO, KTO, SimPO

This module opens the **DPO family**. `anvil/train_dpo.py` grows a `method` switch — `train_preference(method, ...)` dispatches to `dpo` (the Module-8 baseline), `orpo` (single-stage, reference-free, from the base), `kto` (binary good/bad labels, keeps a reference), and `simpo` (reference-free, length-normalized). You re-align Anvil with one alternative and compare it to the DPO baseline with the Module-7 eval — and you learn the data→method decision tree behind the choice. See [`lab.md`](./lab.md) for the step-by-step writeup and the full article for the theory.

## Install

The repo uses **one shared root venv** (`pyproject.toml` + committed `uv.lock`); every module imports its own cumulative `anvil/` package from that single environment. The locked core stack (`trl==1.6.0`, `transformers==5.12.0`, `peft==0.19.1`, `datasets==5.0.0`, `accelerate==1.14.0`, `torch==2.12.0`) is all the offline tests need:

```bash
uv sync                        # from the repo root — installs the locked core stack
```

GPU / eval / serve tooling is installed **per runtime** (it carries conflicting torch/trl pins, so it is deliberately not locked here — see the comments in the root `pyproject.toml`). For this module's GPU path on Colab/Kaggle:

```bash
pip install bitsandbytes==0.49.2   # CUDA only — the QLoRA 4-bit path
```

## Run it

```bash
# ORPO — one stage, from the base, no reference model (or swap "orpo" -> "kto")
uv run --env-file .env python -c "from anvil.train_dpo import train_preference; train_preference('orpo', tier='qlora')"
```

`TRL_EXPERIMENTAL_SILENCE=1` mutes the import warnings from `trl.experimental` (ORPO/CPO). Pin `trl==1.6.0`: ORPO and CPO/SimPO are experimental, and KTO is flagged as migrating.

## Tests (offline — no GPU, no network)

```bash
uv run pytest module-09/tests/
# 6 passed
```

Runs the real ORPO/KTO/SimPO trainers for 2 steps each on the tiny offline Qwen3 fixture, checks the binary KTO dataset shape, and verifies the `method` switch rejects bad names.
