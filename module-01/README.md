# Module 1 — When (Not) to Fine-Tune: The Post-Training Landscape

Your dev environment plus **Anvil's baseline** — load `Qwen/Qwen3-4B-Base`, hand it a few
tool-call prompts, and watch it fail the format. No training yet: that starts in Module 3, on
data from Module 2. This first module proves the base model can't do the job, so the next 14
have a reason to exist.

## Install

The repo uses **one shared root `pyproject.toml` + committed `uv.lock`** for the whole course
(Python 3.12); every `module-NN/` ships the full cumulative `anvil/` tree but shares the
locked core stack (torch, transformers, `trl==1.6.0`, peft, datasets, accelerate). GPU-only and
serving/eval tooling (bitsandbytes, vLLM, lighteval, mergekit, gptqmodel, …) is installed **per
runtime** on your GPU box / Colab — see the comments in the root `pyproject.toml`. Module 1
needs only the locked core.

```bash
uv sync                              # install the pinned core stack
cp module-01/.env.example .env       # then put your HF token in HF_TOKEN=hf_...
```

## Run it

```bash
uv run --env-file .env python -m anvil.baseline
# -> per-prompt raw output + tool_call_parseable: False, then:
#    base model produced 0/3 valid tool calls — this is the gap the course closes
```

The free path is the Colab/Kaggle T4 `notebook.ipynb`. See `lab.md` for the step-by-step.

## Test it

```bash
uv run pytest module-01/tests/                  # offline (tiny fixture) — no GPU, no network, no token
# 3 passed, 1 skipped
ANVIL_LIVE_TESTS=1 uv run pytest module-01/tests/   # also runs the real Qwen3-4B-Base baseline (needs HF_TOKEN)
```

Verified against **trl 1.6.0 · transformers 5.12.0 · peft 0.19.1** (June 2026).
