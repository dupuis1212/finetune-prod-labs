# Module 11 — Free Capability Boosts: Model Merging with mergekit

This module adds `anvil/merge.py`: Anvil can now **combine the weights** of two variants that share its
base — the Module-3 SFT and the Module-8 DPO, both from `Qwen/Qwen3-4B-Base` — into one model with
**no gradient steps, no training GPU**. `write_mergekit_config` writes a **SLERP** YAML for two models
(or **TIES**/`dare_ties` for three or more), `run_mergekit` shells out to `mergekit-yaml` to produce a
complete merged model directory, and you re-run the frozen Module-7 `eval.py` to compare SFT-only /
DPO-only / merged. The rule of the module: a merge can *regress* via **interference**, so you never assume
it improved — you re-evaluate and keep it only if it wins. (`merge.py` also ships `merge_adapter`, the
`merge_and_unload` adapter-fold path, wired here for Module 12 — a *different* operation from mergekit.)

## Key commands

Install: the repo uses **one shared root venv + `pyproject.toml` + `uv.lock`** (Python 3.12). The locked
core (`trl==1.6.0`, `transformers==5.12.0`, `peft==0.19.1`, `datasets==5.0.0`, `accelerate==1.14.0`) is
all the offline path needs. GPU/eval/serve tooling — including **mergekit** — is installed **per runtime**
(it manages its own torch/transformers pins; see the `pyproject.toml` comments), not co-locked:

```bash
uv venv --python 3.12
uv sync                                     # locked core (offline path)
cp module-11/.env.example module-11/.env    # HF_TOKEN only if your variants are on the Hub

pip install mergekit==0.1.4                 # the merge tool (June 2026), per pyproject comments
```

Merge two Anvil variants and re-evaluate (CPU or a modest GPU — no big card needed):

```python
from anvil import merge
merge.write_mergekit_config(["outputs/anvil-sft", "outputs/anvil-dpo"],
                            "merge_config.yaml", method="slerp")
merge.run_mergekit("merge_config.yaml", "outputs/anvil-merged")
```

## Run the offline tests

The smoke test runs **offline** (no GPU, no network): it checks the SLERP-for-two and TIES-for-three
config writers (including the "exactly two" guard) and, via the sibling `merge_adapter` path, that the
Module-7 re-eval works on a merged model. The real mergekit run needs the `mergekit` extra and is not
exercised here.

```bash
uv run pytest module-11/tests/
```

It needs none of the per-runtime extras; it runs on the locked core alone (decision F14 — CI stays green
without a GPU).

See `lab.md` for the step-by-step and the cost line. Verified against **mergekit 0.1.4** and
**trl 1.6.0** (June 2026).
