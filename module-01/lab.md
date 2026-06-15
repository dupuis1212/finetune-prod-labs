# Lab 1 — Setup + Anvil's baseline

**Goal:** set up the post-training stack on a free GPU, wire up your `HF_TOKEN`, and run
`Qwen/Qwen3-4B-Base` on a few tool-call prompts to watch it fail the format — the gap the
rest of the course closes.

**You'll see:** for each prompt, the model's raw output (prose, broken JSON, or no usable
tool call) and a per-example `tool_call_parseable: False`, then:
`base model produced 0/3 valid tool calls — this is the gap the course closes`.

## Steps

1. **Get a Hugging Face token.** Create a free account, then a *fine-grained* token at
   <https://huggingface.co/settings/tokens> with *"Read access to public gated repos"* and
   *"Write access to your repos"* (you'll need write access to push Anvil in Module 14).
   Copy `.env.example` to `.env` and paste it in. Never commit `.env` — the repo's
   `.gitignore` already excludes it. The token is read from the environment, never
   hard-coded:
   ```bash
   cp module-01/.env.example .env   # then put your HF token in HF_TOKEN=hf_...
   ```

2. **Clone the repo and install with uv** (Python 3.12). The repo uses **one shared root
   `pyproject.toml` + committed `uv.lock`** for the whole course — every `module-NN/` ships
   the full cumulative `anvil/` tree, but they share the locked core stack. GPU/serving/eval
   tooling is installed per runtime later (see the `pyproject.toml` comments). Module 1 needs
   only the locked core:
   ```bash
   git clone https://github.com/dupuis1212/finetune-prod-labs && cd finetune-prod-labs
   uv sync   # torch, transformers, trl, peft, datasets, accelerate
   ```

3. **Verify your pins** — the freshness law starts on day one. As of June 2026:
   ```bash
   uv run python -c "import trl, transformers, peft; \
   print('trl', trl.__version__, '| transformers', transformers.__version__, '| peft', peft.__version__)"
   # -> trl 1.6.0 | transformers 5.12.0 | peft 0.19.1
   ```

4. **Pick your GPU.** The default free path is `notebook.ipynb` in Colab or Kaggle (a 16 GB
   T4). Confirm the GPU is visible:
   ```python
   import torch
   print("CUDA available:", torch.cuda.is_available())   # True on a T4 runtime
   ```
   Module 1 doesn't train, so CPU works for the offline test; the live baseline wants the T4.
   Free-tier hours are community figures, subject to change — don't treat them as guaranteed.

5. **Run the baseline.** The whole module lives in `anvil/baseline.py`. `MODEL_ID` is inline
   on purpose — the frozen `get_model_and_tokenizer` factory isn't born until Module 3, so
   Module 1 freezes nothing. The harness loads `Qwen/Qwen3-4B-Base`, builds a **hand-rolled**
   prompt (`build_naive_prompt`, plain string concatenation — *not* `apply_chat_template`,
   which is Module 2's subject), generates a greedy completion for each of the three
   `BASELINE_EXAMPLES`, and judges each output *qualitatively* with `looks_like_tool_call`:
   ```bash
   uv run --env-file .env python -m anvil.baseline
   ```
   ```text
   Q: What's the weather in Paris right now?
     raw: ' Sure! The weather in Paris is currently sunny with a high of 24°C. Let me know if...'
     tool_call_parseable: False
   ...
   base model produced 0/3 valid tool calls — this is the gap the course closes
   ```
   That's expected — a base model has never been *taught* this format. It's the starting
   line, not a defect. (The real, frozen metrics arrive in `anvil/eval.py` at Module 7; the
   baseline here is deliberately qualitative.)

6. **Run the offline smoke test** — no GPU, no network, no token. It runs `run_baseline`
   against the tiny Qwen3 fixture in `tests/fixtures/` (`local_files_only=True`) and checks
   the plumbing — that `run_baseline` returns well-formed `{query, raw_output,
   tool_call_parseable}` dicts, that the detector behaves, that `summarize` reports the score.
   It does **not** assert the model succeeds (a random tiny model won't, just like the base
   model won't):
   ```bash
   uv run pytest module-01/tests/
   # 3 passed, 1 skipped
   ```
   To also reproduce the article's live baseline (needs `HF_TOKEN` and one model download):
   ```bash
   ANVIL_LIVE_TESTS=1 uv run pytest module-01/tests/
   ```

## Try it yourself

1. Add two or three more tool-call examples to `BASELINE_EXAMPLES` and see whether the base
   model gets one right *by accident*. It might — which is exactly why eyeballing a handful of
   examples is not measurement, and why Module 7 builds a real eval.
2. Swap `MODEL_ID` for the fallback `HuggingFaceTB/SmolLM3-3B` and compare how it fails the
   format. (Don't worry about *why* it differs — that's Modules 3 onward.)

## What this lab does NOT do (yet)

No training (SFT is Module 3). No `apply_chat_template` or data formatting (Module 2). No
QLoRA / `BitsAndBytesConfig` (Module 5). No frozen eval metrics — the baseline is qualitative;
`anvil/eval.py` arrives in Module 7. No DPO / GRPO (Modules 8 and 10). No Hub push (Module 14).
**No training, no chat template, no eval metrics yet — Module 1 just proves the base model
can't do the job, so the next 14 modules have a reason to exist.**

---

> Estimated cost: ~$0.00 / a few minutes on a free Colab/Kaggle T4 (June 2026 prices). Module 1
> only loads the base model and runs a few generations — no training. The offline smoke test
> needs no GPU at all.
