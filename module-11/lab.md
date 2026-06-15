# Lab 11 — Merge two Anvils into one (mergekit, SLERP), then re-evaluate

**Goal:** combine an SFT variant and a DPO variant of Anvil (same `Qwen3-4B-Base`) into one model with
mergekit (SLERP) — **no gradient steps, no training GPU** — then re-run the Module-7 eval to compare
SFT-only / DPO-only / merged and decide whether the merge is worth keeping.

**You'll see:** a single merged model directory written by `mergekit-yaml`, and a three-column table on
the frozen Module-7 metrics (`valid_json` / `fn_acc` / `arg_match` / `abstention` / `n`) that shows
whether the merge wins, ties, or regresses (interference).

**Observable result (after the re-eval in step 5):**

```text
SFT-only  {'valid_json': 0.93, 'fn_acc': 0.88, 'arg_match': 0.74, 'abstention': 0.81, 'n': 200}
DPO-only  {'valid_json': 0.95, 'fn_acc': 0.91, 'arg_match': 0.79, 'abstention': 0.86, 'n': 200}
merged    {'valid_json': 0.96, 'fn_acc': 0.92, 'arg_match': 0.81, 'abstention': 0.85, 'n': 200}
```

(Numbers are illustrative — **measure your own**. A merge may or may not win; a regression is a real,
instructive outcome, not a lab failure.)

---

## Step 1 — Setup

Start from the cumulative Module 11 state. The repo uses **one shared root venv + `pyproject.toml` +
`uv.lock`** (Python 3.12); the locked core (`trl==1.6.0`, `transformers==5.12.0`, `peft==0.19.1`,
`datasets==5.0.0`, `accelerate==1.14.0`) is all the **offline** path needs:

```bash
uv venv --python 3.12
uv sync                                     # installs the locked core (offline path)
cp module-11/.env.example module-11/.env    # HF_TOKEN only if your variants live on the Hub
```

mergekit is a **per-runtime** extra (it manages its own torch/transformers pins, so it isn't co-locked
in `uv.lock` — see the `pyproject.toml` comments). Install it where you run the real merge:

```bash
pip install mergekit==0.1.4                 # the merge tool (as of June 2026)
```

You need **at least two Anvil variants that share the base** — the SFT from Module 3
(`outputs/anvil-sft`) and the DPO from Module 8 (`outputs/anvil-dpo`), as local model directories or Hub
repos. No training GPU is required; the merge runs on CPU or a modest card.

## Step 2 — Write the mergekit YAML config (the reproducible recipe)

`anvil/merge.py` writes the config for you. For two models, SLERP — and `write_mergekit_config` enforces
"exactly two", so you can't quietly misuse it:

```python
from anvil import merge

cfg = merge.write_mergekit_config(
    ["outputs/anvil-sft", "outputs/anvil-dpo"],
    "merge_config.yaml",
    method="slerp",
)
print(cfg["merge_method"], cfg["parameters"]["t"])   # slerp 0.5
```

The written `merge_config.yaml` looks like this — `write_mergekit_config` calls
`yaml.safe_dump(cfg, sort_keys=False)`, which emits block style:

```yaml
merge_method: slerp
base_model: outputs/anvil-sft
slices:
- sources:
  - model: outputs/anvil-sft
    layer_range:
    - 0
    - 36
  - model: outputs/anvil-dpo
    layer_range:
    - 0
    - 36
parameters:
  t: 0.5
dtype: bfloat16
```

Two notes. `t: 0.5` is the SLERP interpolation weight — the **hyperparameter** step 6 sweeps. And the
YAML's `base_model:` is the shared base for the *weight arithmetic* — **not** the `base_model:` lineage
field on a Hub model card (Module 14). Same word, two jobs. For three or more models you'd pass
`method="ties"` (or `"dare_ties"`), which emits a flat `models:` list with a `weight` and `density` each.

## Step 3 — Run the merge (no gradients)

`run_mergekit` shells out to mergekit's CLI — there is no `Trainer` and no training loop, only weight
arithmetic:

```python
merge.run_mergekit("merge_config.yaml", "outputs/anvil-merged")
# under the hood: subprocess.run(["mergekit-yaml", "merge_config.yaml",
#                                 "outputs/anvil-merged", "--cuda"], check=True)
```

This writes a **complete merged model directory** to `outputs/anvil-merged/` — full weights, not an
adapter and not a quantized format. The helper passes `--cuda`; for a CPU-only box, edit the shown
`subprocess.run([...])` line in `run_mergekit` to drop the `--cuda` flag (slower, but needs no GPU at
all — that's the point of this module).

## Step 4 — Load the merged model

It's a normal full-precision directory, so the frozen factory loads it like any variant:

```python
from anvil.config import get_model_and_tokenizer
from transformers import AutoModelForCausalLM

_, tokenizer = get_model_and_tokenizer("full")      # tokenizer for the shared base
merged = AutoModelForCausalLM.from_pretrained("outputs/anvil-merged")
```

The merge did not quantize anything — shrinking for serving is Module 12.

## Step 5 — Re-evaluate with Module 7 (unchanged) and decide

This is the step that earns the merge its place. Run the **frozen** `evaluate` on each of the three
models against the held-out `eval` split and put them side by side:

```python
from anvil import data, eval as ev
from transformers import AutoModelForCausalLM

rows = data.load_rows("eval")
for name, path in [("SFT-only", "outputs/anvil-sft"),
                   ("DPO-only", "outputs/anvil-dpo"),
                   ("merged",   "outputs/anvil-merged")]:
    model = AutoModelForCausalLM.from_pretrained(path)
    print(f"{name:9} {ev.evaluate(model, tokenizer, rows)}")
```

**Then make the call.** Keep `merged` only if it beats both parents on the metrics you care about. If it
ties, keep the simpler model. If it regresses — interference — say so and discard it. That honesty is the
lesson: a merge is a bet you settle with the eval, not an assumption.

## Step 6 — (Optional) vary the merge

The merge is a hyperparameter tuned by the eval, not a constant. Two extensions to prove it:

- **Sweep the SLERP weight.** Rewrite `merge_config.yaml` with `t` ∈ {0.3, 0.5, 0.7}, merge each, re-eval,
  and plot a Module-7 metric against `t`. The optimum is chosen by the eval, not by the `0.5` default.
- **Three-way TIES.** Add the Module-10 GRPO variant and call
  `write_mergekit_config([sft, dpo, grpo], method="ties")`. Re-measure: does sign election beat the binary
  SLERP blend on three models?

## Step 7 — Run the offline tests

The smoke test runs **offline** (no GPU, no network). It can't run a real Qwen3 mergekit job (that needs
the `mergekit` extra and full weights), so it verifies the *config writers* (correct SLERP-for-two with
the "exactly two" guard, correct TIES-for-three) and — via the sibling `merge_adapter` path — that the
Module-7 re-eval works on a merged model:

```bash
uv run pytest module-11/tests/
```

## Try it yourself

1. **Three variants with TIES (or `dare_ties`).** Merge SFT + DPO + GRPO and re-measure — does electing
   signs across three task vectors beat the binary SLERP blend?
2. **Sweep `t`.** Plot `fn_acc` against the SLERP weight to find the optimum *by the eval* rather than
   defaulting to `0.5`.

---

> Estimated cost: ~$0.00 / a few minutes on CPU (or a free Colab/Kaggle T4) at June 2026 prices.
> Merging is weight arithmetic — no training GPU, no gradient steps — which is the whole argument of
> this module. (See Module 1's GPU cost notes for the rented-GPU path used by the heavy labs.)
