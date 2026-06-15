# Module 7 lab — Is It Any Better? Task-Grounded Evaluation

**Objective:** prove Anvil beats `Qwen/Qwen3-4B-Base` on its task — build `anvil/eval.py` (five frozen metric signatures), score base-vs-fine-tuned on the held-out split, and print the table that ships in the model card.

## Observable result

Running the eval (programmatically — `eval.py` is a library, see Step 3) prints, for base and fine-tuned, a dict of the three task metrics over the 200-row held-out split:

```text
base      {'valid_json': 0.4X, 'fn_acc': 0.3X, 'arg_match': 0.2X, 'abstention': 0.6X, 'n': 200}
finetuned {'valid_json': 0.9X, 'fn_acc': 0.8X, 'arg_match': 0.7X, 'abstention': 0.9X, 'n': 200}
# (your numbers will vary — measured at temperature=0 (greedy) on YOUR run; never hard-code these)

Anti-forgetting (lm-eval, hellaswag --limit 100):
base 0.XX  ->  finetuned 0.XX   (delta -0.0X)   # a small drop is expected — you decided on purpose

LLM-as-judge (optional, LiteLLM): SKIPPED (no JUDGE_API_KEY set)   # or a score if a key is provided
```

And the offline smoke suite (no GPU, no network) is green:

```bash
uv run pytest module-07/tests/
# 6 passed
```

## Steps

1. **Set up.** Copy the Module 6 tree forward (the cumulative `anvil/` package + `data/` + `tests/`). Sync the locked core stack from the repo root:

   ```bash
   uv sync
   uv run pytest module-06/tests/   # confirm the inherited suite still passes offline
   ```

   The eval tooling is installed **per runtime** (it brings its own torch/trl pins, so it isn't co-locked with the core). On your T4 box / Colab:

   ```bash
   pip install lighteval==0.13.0 lm-eval==0.4.12    # as of June 2026 — re-check the wheels
   ```

   Have `HF_TOKEN` in your environment. Optionally, for the judge, copy `.env.example` to `.env` and set `JUDGE_API_KEY` + `JUDGE_MODEL` (any OpenAI-compatible endpoint via LiteLLM — never hard-coded). The lab runs fine **without** a judge key.

2. **Read the frozen metrics (`anvil/eval.py`).** Five signatures, frozen for the rest of the course (M8–M12, M15 reuse them verbatim):

   - `tool_call_valid_json(pred: str) -> bool` — the **floor**: did the model emit at least one parseable tool call? Uses the shared `parse_tool_calls`, which prefers the Qwen `<tool_call>{...}</tool_call>` shape and falls back to any balanced JSON object with a `name`.
   - `function_name_accuracy(pred, gold) -> float` — fraction of gold call names present in the prediction. For a **negative** (`gold` falsy), success means making *no* call.
   - `argument_match(pred, gold) -> float` — per gold call, **key-to-key** argument match (name must match first). Documented choice: key-to-key, not strict exact match.
   - `evaluate(model, tokenizer, rows, *, max_new_tokens=128) -> dict` — the loop. Generates with `data.render_prompt` (→ `apply_chat_template(..., add_generation_prompt=True)`, never hand-rolled), parses, scores, and aggregates to `{valid_json, fn_acc, arg_match, abstention, n}`. `valid_json` is over positives; `abstention` is over negatives; `n` is the held-out size (printed for honesty).
   - `compare_base_vs_finetuned(base_model, tuned_model, tokenizer, rows, **kwargs) -> dict` — runs `evaluate` on both and returns `{"base": ..., "finetuned": ...}`. **This dict is what you paste into the model card (M14).**

   The `generate` helper uses `do_sample=False` (greedy) so the comparison is reproducible — same decoding for both models.

3. **Compare base vs fine-tuned.** `eval.py` is a library (no CLI), so drive it from a short script or notebook cell. Load both models through the frozen factory and the held-out split through `data.py`:

   ```python
   from anvil import config, data, eval as ev
   from transformers import AutoModelForCausalLM

   base_model, tok = config.get_model_and_tokenizer("full")          # Qwen/Qwen3-4B-Base
   tuned_model = AutoModelForCausalLM.from_pretrained("outputs/anvil-sft/merged")  # your merged M5/M6 weights
   # (or, to keep the adapter separate: from peft import PeftModel;
   #  tuned_model = PeftModel.from_pretrained(base_model, "outputs/anvil-sft"))
   rows = data.load_rows("eval")                                      # held-out: data/anvil_eval.jsonl (n=200)

   table = ev.compare_base_vs_finetuned(base_model, tuned_model, tok, rows)
   print("base     ", table["base"])
   print("finetuned", table["finetuned"])
   ```

   Run on a T4 (it's inference, not training). Both models see the same `rows`, same parser, same greedy decoding — so the delta is the model, not the setup.

4. **Anti-forgetting with `lm-eval`.** Run a bounded general-capability bench on base and tuned, read the delta:

   ```bash
   # as of lm-eval 0.4.12, June 2026 — verify the CLI against the installed wheel first
   lm_eval --model hf --model_args pretrained=Qwen/Qwen3-4B-Base \
           --tasks hellaswag --limit 100 --batch_size auto
   ```

   Repeat on the fine-tuned model (adapter merged/loaded). A small drop is expected — you accept it on purpose and document both numbers. This is the **only** place MMLU/HellaSwag belong here: as a forgetting detector, never as proof of "better." (The offline suite uses the cheap in-process `anti_forgetting_probe` proxy instead, so CI needs no GPU.)

5. **(Optional) LLM-as-judge.** If `JUDGE_API_KEY`/`JUDGE_MODEL` are set, score a few predictions via `ev.llm_judge_score(prompt, prediction)` with an anti-verbosity rubric and a position swap (the bias parade). Otherwise, skip cleanly. The judge is a **signal**; the objective metrics win.

6. **Run the offline tests.** They assert the metric *logic* on hand-built predictions (a valid call, broken JSON, wrong name, partial args) and run `evaluate`/`compare_base_vs_finetuned` on the tiny fixture — no GPU, no network:

   ```bash
   uv run pytest module-07/tests/
   # 6 passed
   ```

## Try it yourself

1. Harden `argument_match` into strict **exact match** (the whole arguments object must be identical) and compare to key-to-key. Watch the verdict shift — that's why you document a metric's strictness.
2. Add an `lm-eval` subtask (e.g. a slice of MMLU) to the anti-forgetting bench and plot the task↑ / general↓ trade-off across both dimensions.

## What this lab does NOT do (on purpose)

No DPO/ORPO/KTO/SimPO and no GRPO (M8–M10) — you *evaluate* a pre-preference Anvil; the re-eval after those stages is announced, not run. No `merge_and_unload`, no GGUF/AWQ/GPTQ (M11/M12). No model card or `push_to_hub` (M14) — you produce the table, you don't publish it. No latency/throughput eval (M13) — this measures quality, not speed. The judge is optional (clean skip without a key).

---

> Estimated cost: ~$0.00 / a few min on a free Colab/Kaggle T4 (June 2026 prices) — task eval is inference over ~200 held-out examples; the `lm-eval` bench is bounded with `--limit`. If you enable the optional LLM-as-judge over an API, add its per-token cost (date it, re-check the provider page — as of June 2026). The offline smoke suite runs with `uv run pytest module-07/tests/`.
