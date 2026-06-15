# Module 14 — Ship It: Publishing, Model Cards, and Reproducibility

This module ships Anvil to the Hugging Face Hub and makes the recipe re-runnable. `anvil/hub.py` builds a complete **model card** (`build_model_card` — YAML front matter with `base_model: Qwen/Qwen3-4B-Base` for the Hub's auto-lineage, plus usage, dataset, license, limitations, and the Module-7 base-vs-fine-tuned eval table), pushes the adapter, merged model, and GGUF to `anvil-qwen3-4b-<stage>` repos (`push_model`, always model + tokenizer + card), and captures the pinned stack with `reproducibility_manifest`. The full write-up is in [`lab.md`](./lab.md).

## Key commands

```bash
# Prove the publishing + reproducibility plumbing offline (no GPU, no network, no token).
uv run pytest module-14/tests/

# Build a card and (optionally) push, with HF_TOKEN set (scope: write).
uv run --env-file .env python -c "from anvil import hub; print(hub.build_model_card('dupuis1212/anvil-qwen3-4b-dpo', stage='dpo'))"
uv run huggingface-cli whoami        # confirm your Hub identity before pushing
```

## Install

The repo uses **one shared root virtualenv** (`pyproject.toml` + `uv.lock` at the repo root); `uv sync` from the root installs the locked core stack (`torch`, `transformers==5.12.0`, `trl==1.6.0`, `peft==0.19.1`, `datasets==5.0.0`, `accelerate==1.14.0`, `huggingface_hub>=1.0,<2`, `pytest`). That core is all this module needs — publishing is I/O, not compute.

GPU / eval / serving tooling is installed **per runtime**, not locked here (each manages its own conflicting torch/trl pins — see the comments in the root `pyproject.toml`): e.g. `bitsandbytes==0.49.2` (QLoRA, CUDA), `lighteval==0.13.0 lm-eval==0.4.12` (M7 eval), `gptqmodel==7.1.0` + llama.cpp (M12 quantize), `vllm==0.23.0` (M13 serving). None of them are needed to publish or to run the offline tests.

Copy `.env.example` to `.env` and set `HF_TOKEN` (write scope). Never commit `.env`.

## Tests

```bash
uv run pytest module-14/tests/
```

Runs **offline** — no GPU, no network, no token (`conftest.py` sets `HF_HUB_OFFLINE=1`). The suite builds the model card and asserts it carries the `base_model:` link, the license, the `apply_chat_template` usage idiom, and the rendered base-vs-fine-tuned table, and that `reproducibility_manifest` pins the TRL 1.x line. `push_model` is exercised only via the documented live command (an `HF_TOKEN` with write scope); the offline suite never calls the Hub. The command above runs Module 14's slice; the monthly CI (`.github/workflows/smoke.yml`) runs the **whole course's** offline suite (every module's tests) to catch stack churn before a reader does (decision F14).
