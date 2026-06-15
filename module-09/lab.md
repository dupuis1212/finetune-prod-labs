# Module 9 lab — The DPO family: re-align Anvil with ORPO or KTO

**Objective:** extend `train_dpo.py` with a `method` switch (`dpo`/`orpo`/`kto`/`simpo`), re-align Anvil with ONE alternative — ORPO (from the base, no separate SFT) or KTO (on binary data derived from the pairs) — and compare it to the Module-8 DPO baseline with `eval.py`.

**Observable result:** the loss for your chosen method goes down on a free T4, the run finishes in QLoRA, and `eval.py` prints a small comparison table (DPO-Anvil vs your new variant) with `valid_json`, `fn_acc`, `arg_match` side by side. Offline, the smoke test runs the real ORPO/KTO/SimPO trainers for 2 steps each on the tiny model with `uv run pytest module-09/tests/`:

```text
......                                                            [100%]
6 passed in ~16s
```

This module's `anvil/` package is the cumulative tree from Module 8 plus the `method` switch — the only files that changed are `anvil/train_dpo.py`, `anvil/data.py` (the KTO binary derivation), `tests/smoke_test.py`, this `lab.md`, the notebook, and `README.md`. Everything else (`config.py`, `train_sft.py`, `eval.py`, the dataset) is inherited unchanged and still passes the smoke tests for Modules ≤ 9.

---

## Steps

### 1. Set up (Colab/Kaggle T4)

Open the notebook on a free **T4 (16 GB)** runtime. Install the pinned stack (verified June 2026 — see `finetune-prod/references/STACK-GROUNDTRUTH.md`):

```bash
uv pip install trl==1.6.0 peft==0.19.1 transformers==5.12.0 \
               datasets==5.0.0 accelerate==1.14.0 bitsandbytes==0.49.2
```

Put `HF_TOKEN` in the environment (copy `.env.example` to `.env`; never commit it, never hard-code the key — the code reads `os.environ["HF_TOKEN"]`). Confirm the GPU:

```python
import torch; assert torch.cuda.is_available()
```

### 2. The `method` switch in `train_dpo.py`

The dispatcher `train_preference(method, ...)` routes to one of four trainers. The TRL v1 idioms are unchanged from Module 3 (`processing_class=tokenizer`, never `tokenizer=`; `max_length`, never `max_seq_length`; hyperparameters live on the `*Config`):

- `dpo` — the Module-8 baseline, untouched: `from trl import DPOTrainer`, a reference model created automatically, `beta`.
- `orpo` — `from trl.experimental.orpo import ORPOConfig, ORPOTrainer` (**experimental**); starts from the **base** (no prior SFT), no reference model, single stage, on the preference pairs.
- `kto` — `from trl import KTOConfig, KTOTrainer` (top-level today, but TRL warns it's migrating to `trl.experimental.kto`); trains a fresh adapter on the base (same as ORPO) and keeps a reference, on the **binary** split.
- `simpo` — `from trl.experimental.cpo import CPOConfig, CPOTrainer`; built as `CPOConfig(loss_type="simpo", cpo_alpha=0.0, simpo_gamma=0.5, ...)`. There is **no** `SimPOTrainer`.

`PREFERENCE_METHODS = ("dpo", "orpo", "kto", "simpo")` — any other name raises `ValueError`. The conftest sets `TRL_EXPERIMENTAL_SILENCE=1` to mute the experimental-import warnings.

### 3. (KTO only) the binary derivation

KTO does not eat pairs. `anvil/data.py`'s `make_kto_dataset` splits each `(prompt, chosen, rejected)` pair into **two** rows — the `chosen` labelled `True`, the `rejected` labelled `False` — yielding the KTO schema `{prompt, completion, label}`. In production you'd *collect* this binary signal (👍/👎 on tool calls) directly; here it's synthesized from Module 8's pairs for the demo.

### 4. Run your alternative

Pick ONE and run it in QLoRA on the T4:

```python
from anvil.train_dpo import train_preference

# Path A — ORPO: one stage, from the base, no reference model
trainer = train_preference("orpo", tier="qlora", use_lora=True, data_limit=2000)

# Path B — KTO: binary labels, keeps a reference (fresh adapter on the base, same as ORPO)
# trainer = train_preference("kto", tier="qlora", use_lora=True, data_limit=2000)
```

Watch the loss descend, exactly as DPO did in Module 8. The adapter saves to `outputs/anvil-orpo` (or `-kto`).

### 5. Compare to the DPO baseline (reuse Module 7)

Run `eval.py`'s `compare_base_vs_finetuned` over the held-out `eval` split for your Module-8 DPO adapter and your new variant, and print the table:

```text
            valid_json   fn_acc   arg_match   n
DPO  (M8)        0.86     0.81        0.74    60
ORPO (M9)        0.84     0.83        0.71    60
```

(Illustrative numbers — yours will differ.) Read it honestly: on this small demo the differences are small and noisy. The point is the *mechanism* and the *choice*, not a definitive leaderboard.

### 6. Cost / time

Note the wall-clock of your alignment run and the eval pass, then record it in the cost line below.

### 7. Tests

Run the offline smoke test from the repo root — no GPU, no network:

```bash
uv run pytest module-09/tests/
```

It runs a real 2-step run of `orpo`, `kto`, and `simpo` on the tiny offline model (`tier="tiny"`), asserts the binary KTO dataset has exactly `{prompt, completion, label}` with both `True` and `False` present, and checks that a bad method name raises `ValueError`.

---

## Try it yourself

1. Run the **second** alternative (if you did ORPO, do KTO — or vice versa) and add its row to the `eval.py` table. Now you can read DPO vs ORPO vs KTO on the same held-out task.
2. Run **SimPO** via `train_preference("simpo", ...)` and vary the margin (`simpo_gamma`). Watch the effect on the *average length* of the generated tool calls — SimPO is length-normalized, so this is where its character shows.

---

> Estimated cost: ~$0.00 / a few min on a free Colab/Kaggle T4 (June 2026 prices). A 4B QLoRA preference pass on a 2k-example subsample finishes in roughly the same window as the Module-8 DPO run; see Module 1's GPU cost notes. The offline smoke test runs in ~16s on CPU.
