# Module 7 — Is It Any Better? Task-Grounded Evaluation

This module gives Anvil a numeric verdict. It adds `anvil/eval.py` with five frozen metric signatures — `tool_call_valid_json`, `function_name_accuracy`, `argument_match`, `evaluate`, `compare_base_vs_finetuned` — that score a model on its *actual task* (valid tool calls, right name, right arguments) on the held-out `eval` split, base-vs-fine-tuned. The output is the table that lands in Anvil's model card (M14), plus hooks for a bounded `lm-eval` anti-forgetting bench and an optional LLM-as-judge via LiteLLM. From here on, this eval is re-run after every training stage. See `lab.md` for the step-by-step writeup.

## Install

The repo uses **one shared root venv** (`pyproject.toml` + committed `uv.lock`); the offline smoke suite runs on that locked core alone — no GPU, no network. Sync from the repo root:

```bash
uv sync
```

The eval tooling is installed **per runtime** (it brings its own torch/trl pins and can't be co-locked with the core training stack — see the comments in the root `pyproject.toml`). On your GPU box / Colab:

```bash
pip install lighteval==0.13.0 lm-eval==0.4.12    # as of June 2026 — re-check the wheels before a run
```

## Key commands

```bash
# Compare base vs fine-tuned on the held-out split (T4 inference — eval.py is a library, drive it
# from a cell/script): see lab.md Step 3 for the snippet using
#   config.get_model_and_tokenizer("full") + data.load_rows("eval") + eval.compare_base_vs_finetuned

# Anti-forgetting mini-bench (bounded to stay cheap):
lm_eval --model hf --model_args pretrained=Qwen/Qwen3-4B-Base --tasks hellaswag --limit 100 --batch_size auto
```

Optional LLM-as-judge: set `JUDGE_API_KEY` + `JUDGE_MODEL` in `.env` (see `.env.example`) and call `eval.llm_judge_score(...)`. The lab runs fine without it.

## Offline tests

```bash
uv run pytest module-07/tests/
# 6 passed — runs offline (no GPU, no network); GPU/lm-eval/judge checks are marked and skipped.
```

The smoke test asserts the metric logic on hand-built predictions (valid call / broken JSON / wrong name / partial args / abstention) and runs `evaluate`/`compare_base_vs_finetuned` end to end on the tiny Qwen3 fixture.
