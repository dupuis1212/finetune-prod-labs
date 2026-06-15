# Module 6 — Go Faster: Unsloth and Config-as-Code (Axolotl)

This module replays Anvil's Module-5 QLoRA through **Unsloth**, an optional drop-in accelerator, and measures the real speedup and VRAM drop on the same free T4 — same QLoRA (4-bit NF4 base + LoRA adapters, same SFT loss), same output artifact, just faster fused-kernel execution. It lives behind a new `tier="unsloth"` in `anvil/config.py` (the one place model choices live), so `train_sft.py` and the `SFTTrainer`/`SFTConfig` flow run unchanged. It also adds an equivalent **Axolotl** recipe (`configs/anvil-qlora.yml`) that trains the same Anvil from one declarative YAML — config-as-code. Both are optional: `tier="qlora"` stays the default (vendor-neutrality, decision F11).

## Key commands

```bash
# Replay the QLoRA via Unsloth on a CUDA GPU (T4), inside the notebook:
python -c "from anvil.train_sft import train_sft; train_sft(tier='unsloth', use_lora=True)"

# Run the equivalent Axolotl recipe (optional, config-as-code):
axolotl train configs/anvil-qlora.yml
```

## Install

The repo uses **one shared root `pyproject.toml` + `uv.lock`** for the core training stack (`torch`, `transformers`, `trl==1.6.0`, `peft`, `datasets`, `accelerate`) — that's all the offline tests need. GPU/eval/serve tooling is installed **per runtime** (each manages its own conflicting pins; see the comments in the root `pyproject.toml`). For this module, on your CUDA GPU:

```bash
uv pip install "unsloth==2026.6.7"     # CUDA only; brings its own compatible trl
uv pip install "axolotl==0.17.0"       # optional — only for the config-as-code path
```

> Unsloth's PyPI version is **date-style** (`2026.6.7`), not a GitHub `v0.1.x-beta` tag. Re-check both versions on PyPI before a run — the stack churns. `FastLanguageModel` signatures move between releases: copy them from a current official Unsloth notebook.

## Run the offline tests

The smoke tests run on CPU with no network — they verify the vendor-neutral plumbing (an actionable error when Unsloth is absent, and the Axolotl recipe matching the TRL run). The real accelerated run is a `gpu`-marked test, skipped cleanly when no CUDA device is present:

```bash
uv run pytest module-06/tests/
```

See `lab.md` for the full step-by-step writeup and the measured cost/time line.
