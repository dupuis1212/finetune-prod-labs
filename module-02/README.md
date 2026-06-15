# Module 2 — Data Is the Model: Curation and Chat Templates

This module builds **Anvil's data layer**: `anvil/data.py` loads the tool-calling fixture (a subsample of the Apache-2.0 `argilla/Synth-APIGen-v0.1`), reshapes every row to Anvil's frozen `{messages, tools}` schema, and applies Qwen3's chat template with `tokenizer.apply_chat_template(messages, tools=..., tokenize=False, add_generation_prompt=...)` — never by hand. It exposes the data contract (`row_to_messages`, `load_anvil_dataset`, `format_example`, `render_prompt`) that every downstream module — SFT (M3), eval (M7), DPO (M8), GRPO (M10) — consumes. No training and no GPU here: this is data preparation on CPU.

See `lab.md` for the full step-by-step writeup, and `../finetune-prod/content/module-02.md` for the article.

## Setup

The repo uses **one shared root venv** (`pyproject.toml` + committed `uv.lock`); the core training stack (`torch`, `transformers==5.12.0`, `trl==1.6.0`, `peft`, `datasets==5.0.0`, `accelerate`) is locked there and is all this module needs. GPU / eval / serving tooling (bitsandbytes, unsloth, lighteval, vllm, gptqmodel, mergekit) is installed **per runtime**, not locked — see the comments in the root `pyproject.toml`.

```bash
uv sync                                      # install the locked core stack (run from repo root)
cp module-02/.env.example module-02/.env     # paste your HF_TOKEN; never commit .env
```

`HF_TOKEN` is only needed to download the Qwen3-4B-Base tokenizer and the source dataset.

## Key commands

```bash
# Inspect the data: split sizes + one fully templated, tokenized example
uv run --env-file .env python -m anvil.data

# Rebuild / resize the committed fixture (needs network + HF_TOKEN)
python data/build_data.py
```

## Tests

The offline smoke test runs with no GPU and no network (it loads the tiny local `tests/fixtures/tiny-qwen3`, which carries Qwen3-4B-Base's real tool-calling chat template):

```bash
uv run pytest module-02/tests/
# 4 passed
```
