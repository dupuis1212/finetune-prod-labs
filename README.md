# Fine-Tuning in Production — labs (Anvil)

Forge **Anvil**: take one open base model (`Qwen/Qwen3-4B-Base`, Apache-2.0) and one dataset all the
way through the modern post-training pipeline — **data → SFT → LoRA/QLoRA → DPO → GRPO → task-grounded
eval → merge → quantize → serve → publish to the Hugging Face Hub** — on a free Colab/Kaggle T4.

These are the labs for the free course **[Fine-Tuning in Production](https://github.com/dupuis1212/finetune-prod-labs)**.
Each `module-NN/` is a self-contained, cumulative snapshot of the `anvil/` package as it stands after
that module.

## What Anvil does (the measurable task)

Given a user request and a set of tool schemas, Anvil emits a valid tool call —
`<tool_call>\n{"name": ..., "arguments": {...}}\n</tool_call>` — or correctly declines when no tool
fits. Quality is *measured* (valid-JSON rate, function-name accuracy, argument match, abstention),
base vs fine-tuned, on a held-out split. That's what turns "did fine-tuning help?" into a number.

## The pipeline, module by module

| Module | Topic | Anvil increment |
|---|---|---|
| 01 | When (not) to fine-tune | baseline: the base model fails the tool-call format |
| 02 | Data & chat templates | `anvil/data.py` — format the dataset via `apply_chat_template` |
| 03 | SFT from scratch | `train_sft.py` + `config.py` factory — Anvil v0 |
| 04 | LoRA | train ~1% of the weights (`lora_config`) |
| 05 | QLoRA | 4-bit NF4 base → fits a free T4 |
| 06 | Unsloth & Axolotl | optional accelerator + config-as-code |
| 07 | Task-grounded eval | `eval.py` — base-vs-fine-tuned metrics |
| 08 | DPO | `train_dpo.py` — preference tuning |
| 09 | DPO family | ORPO / KTO / SimPO (`train_preference`) |
| 10 | GRPO + RLVR | `train_grpo.py` — verifiable reward |
| 11 | Model merging | `merge.py` — `merge_and_unload` + mergekit |
| 12 | Quantization | `quantize.py` — GGUF / AWQ / GPTQ |
| 13 | Serving | `serve.py` — vLLM / Ollama / TGI |
| 14 | Publishing | `hub.py` — `push_to_hub` + model card |
| 15 | Capstone | `pipeline.py` — the whole run, end to end |

## Setup

```bash
git clone https://github.com/dupuis1212/finetune-prod-labs.git
cd finetune-prod-labs
uv venv --python 3.12 && uv sync          # installs the locked core training stack
cp .env.example .env                       # add your HF_TOKEN
```

The repo uses **one shared root environment** (`pyproject.toml` + committed `uv.lock`). The core
stack (`trl==1.6.0`, `transformers==5.12.0`, `peft==0.19.1`, `datasets==5.0.0`, `accelerate==1.14.0`,
`torch==2.12.0`) is what every offline test runs on. GPU/serving/eval tooling (bitsandbytes, Unsloth,
vLLM, mergekit, gptqmodel, lighteval/lm-eval) is installed **per runtime** — see the comment block in
`pyproject.toml` (each manages its own conflicting torch/trl pins, so they can't be co-locked).

## Run the offline test suite (no GPU, no network, no token)

A fine-tuning course can't fake the model, so each smoke test runs the real trainers for 1–2 steps on
a tiny Qwen3 fixture (`tests/fixtures/tiny-qwen3`, 160 KB) that carries Qwen3-4B-Base's exact
tool-calling chat template. The whole suite is deterministic and offline:

```bash
uv run pytest $(for n in 01 02 03 04 05 06 07 08 09 10 11 12 13 14 15; do echo module-$n/tests; done) -q
# 56 passed, 2 skipped   (the 2 skips are the live + gpu tests)

ANVIL_LIVE_TESTS=1 uv run pytest ...   # also run real-model tests (needs HF_TOKEN)
ANVIL_GPU_TESTS=1  uv run pytest ...    # also run CUDA tests (QLoRA 4-bit, etc.)
```

## GPU policy & cost

Default path is **free to learn**: Colab/Kaggle T4 (16 GB) + QLoRA. A few heavy labs (GRPO) document
a rented-GPU path with estimated costs. Free-tier limits and rented-GPU prices are community/provider
figures as of June 2026 and change — treat them as estimates.

## Data & license

`data/` is a reformatted subsample of [`argilla/Synth-APIGen-v0.1`](https://huggingface.co/datasets/argilla/Synth-APIGen-v0.1)
(Apache-2.0, open-model-generated). See `data/README.md`. Anvil's base model and dataset are both
Apache-2.0, so you can republish your fine-tune freely.
