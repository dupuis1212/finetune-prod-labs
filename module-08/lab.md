# Module 8 lab — Align Anvil with DPO

**Objective:** align Anvil with **DPO** on a free Colab/Kaggle T4 — build `(prompt, chosen, rejected)` triples from the fixture, run `train_dpo.py` from the SFT checkpoint (QLoRA, frozen reference model), then re-run Module 7's `eval.py` to show the DPO-vs-SFT delta.

**Observable result:** the DPO loss falls and the reward margin (`rewards/margins`, chosen − rejected) climbs in the TRL logs, then `eval.py` prints a base / SFT / DPO table on the held-out split plus a stable anti-forgetting line:

```bash
uv run --env-file .env python -m anvil.train_dpo
```

```text
{'loss': 0.69, 'rewards/chosen': 0.00, 'rewards/rejected': 0.00, 'rewards/margins': 0.00, ...}
{'loss': 0.42, 'rewards/chosen': 0.31, 'rewards/rejected': -0.58, 'rewards/margins': 0.89, ...}
{'loss': 0.28, 'rewards/chosen': 0.52, 'rewards/rejected': -1.04, 'rewards/margins': 1.56, ...}
Anvil (DPO) saved. Final loss: 0.28
```

(Numbers are illustrative — yours will differ by run, GPU, and data subsample.)

## Steps

This builds cumulatively on Module 7. New this module: `anvil/train_dpo.py`. Modified: `anvil/data.py` (preference-pair construction), `tests/smoke_test.py`, this `README.md`. Everything else (`config.py`, `train_sft.py`, `eval.py`, `data/`, `.env.example`, `pyproject.toml`) is inherited unchanged.

1. **Set up.** Open the notebook on Colab/Kaggle with a **T4 runtime** (16 GB). The pinned stack from Modules 1–7 is already installed; confirm `trl==1.6.0`, `peft==0.19.1`, `transformers==5.12.0`, plus the GPU-only QLoRA extra `bitsandbytes==0.49.2` (installed per-runtime — see `pyproject.toml`). Put `HF_TOKEN` in the environment (`.env`). You also need the **SFT checkpoint** from Module 3 — re-run `train_sft(tier="qlora", use_lora=True)` if you don't have a saved adapter handy.

2. **Build the preference pairs.** In `anvil/data.py`, `make_preference_pairs(split, tokenizer, *, limit=None)` reads the *positive* rows of a split, renders the gold call as `chosen` via the frozen chat template (`to_prompt_completion`), and degrades it into `rejected` — one mode per pair, rotated by `i % 3`:
   - `_wrong_name` — append `_v2` to the function name (a call to a function that doesn't exist),
   - `_drop_args` — keep the name, empty the `arguments` (right tool, useless call),
   - `_PROSE_REJECT` — a chatty sentence with no tool call (the verbose preamble we want to un-teach).

   `make_preference_dataset(...)` wraps the triples into a 🤗 `Dataset` with `{prompt, chosen, rejected}` columns. It builds from `train`, **never** from the held-out `eval` split (anti-leakage). The construction is deterministic (the chat template + the `i % 3` rotation are seed-free and reproducible).

3. **Run the DPO training.** `anvil/train_dpo.py` → `train_dpo(*, tier, use_lora, beta=0.1, ...)`:
   - loads the policy via `config.get_model_and_tokenizer(tier)` (the frozen Module 5 factory; `tier="qlora"` = 4-bit NF4 base),
   - builds the preference dataset with `data.make_preference_dataset("train", tokenizer, limit=data_limit)`,
   - builds `config.dpo_args(output_dir=..., beta=beta, ...)` → a `DPOConfig` with `beta=0.1`, `max_length=1024`, `learning_rate=5e-6`,
   - constructs `DPOTrainer(model=..., args=..., train_dataset=..., processing_class=tokenizer, peft_config=...)` — **no `ref_model`**: with a PEFT policy the reference is the adapter-disabled base, managed automatically,
   - calls `trainer.train()` and `trainer.save_model(output_dir)`.

   Run it: `uv run --env-file .env python -m anvil.train_dpo` (calls `train_dpo(tier="qlora", use_lora=True)`). TRL v1 idioms only: `processing_class` (never `tokenizer=`), `max_length` on the config (never `max_seq_length`). `DPOTrainer` is imported from top-level `trl` (stable) — never `trl.experimental`.

4. **Watch the run.** The loss should fall and `rewards/margins` should climb — the policy preferring `chosen` over `rejected` by a widening gap. A margin that explodes while the loss flatlines at zero is over-optimization (lower the learning rate before touching `beta`). For contrast, try a high `beta` (e.g. `train_dpo(..., beta=0.5)`) and notice how little changes — that's the conservative end of the knob.

5. **Re-evaluate with Module 7.** `eval.py` is inherited from Module 7 **unchanged**. Score base / SFT / DPO over the held-out split:

   ```python
   from anvil import data, eval as evaluate
   rows = data.load_rows("eval")
   table = evaluate.compare_base_vs_finetuned(base_model, dpo_model, tokenizer, rows)
   forget = evaluate.anti_forgetting_probe(dpo_model, tokenizer)
   ```

   This is the same table that ships in Anvil's model card (Module 14): `valid_json`, `fn_acc`, `arg_match`, `abstention`, plus the anti-forgetting probe. The point is to **measure** the DPO-vs-SFT gain, not assume it.

6. **Record cost/time.** Note the wall-clock and write it in the cost line at the bottom of this file.

7. **Run the offline tests.** `tests/smoke_test.py` builds preference triples on the tiny CPU fixture and runs a real 2-step `DPOTrainer` — verifying `chosen != rejected`, that the verbose-prose degradation mode appears across the rows, that `dpo_args(beta=...)` carries `beta` and `max_length`, and that the trainer logs preference metrics (`rewards/chosen`/`loss`). No GPU, no network:

   ```bash
   uv run pytest module-08/tests/
   ```

   The CUDA-only QLoRA path (`tier="qlora"`, bitsandbytes) lives in the GPU notebook and is skipped cleanly when no CUDA device is present.

## Try it yourself

1. **Sweep `beta`** (`0.05`, `0.1`, `0.5`) and watch both the reward margins and the Module 7 table — find the trade-off between alignment strength and forgetting. Too high barely moves; too low risks degeneration.
2. **Change the `rejected` strategy** — make *every* pair a verbose-prose rejection, or *every* pair a wrong-name rejection — and see which degradation buys the biggest concision/accuracy gain at eval. (The prose mode fights verbosity most directly.)

## What this lab does NOT do

No ORPO/KTO/SimPO (Module 9 — ORPO and SimPO are `trl.experimental`, KTO is stable top-level like DPO); no GRPO or `reward_fn` (Module 10 — DPO is offline on fixed pairs, not RL with a verifiable reward); no PPO (`trl.experimental.ppo`, historical only); no merging/quantization/serving/Hub push (Modules 11–14).

> Estimated cost: ~$0.00 / ~20–40 min on a free Colab/Kaggle T4 (June 2026 prices). A QLoRA DPO run on a 4B model is offline (no RL rollouts) and fits a free 16 GB T4 — see Module 1's GPU cost notes for the rented-GPU path.
