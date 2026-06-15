# Module 14 — Ship It: Publishing, Model Cards, and Reproducibility

**Objective:** publish Anvil (adapter, merged model, GGUF) to the Hugging Face Hub under `anvil-qwen3-4b-<stage>` repos, each with a full model card (`base_model:` lineage + the Module-7 base-vs-fine-tuned eval table), pin the recipe (seeds, `uv.lock`, dataset/base revisions), and prove the pipeline stays re-runnable with an offline CI smoke-test.

## Observable result

```bash
# Offline — no GPU, no network, no token. Run from the repo root.
uv run pytest module-14/tests/
```

```text
module-14/tests/smoke_test.py ...                                  [100%]
3 passed
```

Then, with an `HF_TOKEN` (scope **write**) set, building the card and pushing prints the repo URL:

```text
https://huggingface.co/dupuis1212/anvil-qwen3-4b-toolcalling
```

On the Hub, each repo page renders the model card (the "base model" widget, the license tag, the datasets link, and the base-vs-fine-tuned table) and the lineage: `-toolcalling` shows as a *finetune* of `Qwen/Qwen3-4B-Base`, `-sft`/`-dpo` as *adapters*, `-gguf` as *quantized* — all from one `base_model:` field.

## Prerequisites

- Modules 1–13 done: Anvil trained (QLoRA M5), aligned (DPO M8), the M7 eval (`anvil/eval.py`), and the M12 merge/quantize artifacts (`anvil/merge.py`, `anvil/quantize.py`).
- A **Hugging Face account** and an **`HF_TOKEN` with write access** in your environment. Create a fine-grained token at <https://huggingface.co/settings/tokens> with "Write access to your repos". Put it in `.env` (copy from `.env.example`) — **never commit it, never paste it in a code block.**
- **No GPU.** Publishing is I/O, not compute. The offline tests need none of the GPU/serving extras.

## Steps

### 1. Wire your token and confirm your identity

Copy `.env.example` to `.env` and set `HF_TOKEN`. Confirm who you are:

```bash
uv run huggingface-cli whoami
```

Check the `huggingface_hub` API against your installed wheel before relying on a signature — it moves (`HfApi.create_repo`, `upload_folder`, the `create_pr` flag). The repo pins `huggingface_hub>=1.0,<2` (see `pyproject.toml`).

### 2. Build the model card offline (`anvil/hub.py`)

`build_model_card(repo_id, *, comparison=None, stage="sft", base_model=..., dataset=..., library="peft")` returns the full card as a **string** (YAML front matter + Markdown body) — pure, testable, no network:

```python
from anvil import hub

card = hub.build_model_card("dupuis1212/anvil-qwen3-4b-dpo", stage="dpo")
print(card)   # eyeball the base_model:, license:, tags:, Usage, Limitations
```

`hub.BASE_MODEL` (`"Qwen/Qwen3-4B-Base"`) and `hub.DATASET` (`"argilla/Synth-APIGen-v0.1"`) are module constants so they never drift. The body's Usage block teaches the right idiom (`apply_chat_template` with `tools=`, M2).

### 3. Branch the M7 eval into the card

Pass the `{"base": {...}, "finetuned": {...}}` dict from `compare_base_vs_finetuned` (M7, frozen — do **not** re-implement it). `hub._render_eval_table` renders `valid_json` / `fn_acc` / `arg_match` / `abstention`:

```python
comparison = {  # from anvil.eval.compare_base_vs_finetuned(...) — measured on the held-out split
    "base":      {"valid_json": 0.10, "fn_acc": 0.12, "arg_match": 0.05, "abstention": 0.40, "n": 200},
    "finetuned": {"valid_json": 0.98, "fn_acc": 0.93, "arg_match": 0.88, "abstention": 0.85, "n": 200},
}
card = hub.build_model_card("dupuis1212/anvil-qwen3-4b-toolcalling",
                            comparison=comparison, stage="dpo", library="transformers")
```

### 4. Push the three artifacts (`hub.push_model`)

Always **model + tokenizer + card**. `push_model` writes the card into the folder as `README.md`, creates the repo, and uploads the whole folder (the token comes from `os.environ["HF_TOKEN"]`, never an argument):

```python
hub.push_model("outputs/anvil-sft",    "dupuis1212/anvil-qwen3-4b-sft",         card=adapter_card, private=True)
hub.push_model("outputs/anvil-merged", "dupuis1212/anvil-qwen3-4b-toolcalling", card=merged_card,  private=True)
hub.push_model("outputs/anvil-gguf",   "dupuis1212/anvil-qwen3-4b-gguf",        card=gguf_card,    private=True)
```

`upload_folder` doesn't care which artifact it is — a PEFT adapter goes up as `adapter_model.safetensors` + `adapter_config.json`; the merged model as full weights. **Push `private=True` first**, inspect each page (rendered card + lineage), then flip to public from the repo settings. For a later card fix, use the `create_pr=True` form to open a PR instead of committing to `main`.

### 5. Pin the recipe (reproducibility — decision F14)

- Seeds are already fixed in `anvil/config.py` (`seed=0` on `sft_args`/`dpo_args`/`grpo_args`).
- Commit `uv.lock` (transitive pins — `uv sync` rebuilds the exact env).
- Pin the dataset and base-model revisions: `load_dataset(..., revision="<sha>")`, `from_pretrained(MODEL_ID, revision="<sha>")`.
- Capture the live stack:

```python
hub.reproducibility_manifest(seed=0)
# {'seed': 0, 'base_model': 'Qwen/Qwen3-4B-Base', 'dataset': 'argilla/Synth-APIGen-v0.1',
#  'versions': {'trl': '1.6.0', 'peft': '0.19.1', 'transformers': '5.12.0', ...}}
```

Honest caveat: a fixed seed makes the recipe reproducible *in intent and order of magnitude*, not bit-for-bit (CUDA kernels aren't fully deterministic).

### 6. Wire the offline CI smoke-test

Add `.github/workflows/smoke.yml`: on push and on a monthly cron, `uv sync` then the whole course's offline suite (every module's tests) — **offline, no GPU, no network, no `HF_TOKEN`**:

```yaml
on:
  push:
  schedule:
    - cron: "0 6 1 * *"          # monthly: catch stack churn before a reader does
jobs:
  smoke:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v5
      - run: uv sync
      - run: uv run pytest $(for n in 01 02 03 04 05 06 07 08 09 10 11 12 13 14 15; do echo module-$n/tests; done) -q
```

The suite (`tests/smoke_test.py`) builds the card and asserts it carries `base_model: Qwen/Qwen3-4B-Base`, `license: apache-2.0`, the `apply_chat_template` usage idiom, and the rendered eval table, and that `reproducibility_manifest` pins the `trl` 1.x line — all with no network. `push_model` is exercised only via the documented live command (an `HF_TOKEN` with write scope), not the offline suite — the offline tests never call the Hub.

### 7. Verify offline

```bash
uv run pytest module-14/tests/
# 3 passed
```

## Try it yourself

1. Add a structured **`model-index:`** block to the card's YAML (the eval metrics as data, not just a Markdown table) and see how the Hub renders it. Verify the exact schema against the Hub model-card docs first.
2. Push a **card update** with `create_pr=True` (open a PR on the repo instead of committing to `main`), then merge it from the Hub UI.

## What this lab does NOT do

No re-training (you publish the existing adapter/merged/GGUF; Module 14's own offline tests just build the card and check the manifest — the trainer-replay-on-a-nano-model tests live in the earlier modules' suites). No re-implementing the M7 eval (you reuse `compare_base_vs_finetuned`). No merge/quantize (M12) or serving (M13) re-taught. Not the versioned v1.0 release or the end-to-end debrief (M15). No GPU; the CI is offline.

---

> Estimated cost: ~$0.00 / a few minutes on no GPU (June 2026 prices). Publishing is I/O — the only cost is upload time; the offline CI runs free on GitHub Actions. See Module 1's GPU cost notes for the paid paths used by the heavier labs.
