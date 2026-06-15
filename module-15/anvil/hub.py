"""Ship Anvil (Module 14): push to the Hub with a complete model card + reproducibility.

The published model IS the portfolio artifact (decision F10): a public, reproducible repo with a
model card whose YAML ``base_model:`` links it back to Qwen3-4B-Base (the Hub auto-shows the
adapter/merge/quantized lineage), the dataset, the license, and the base-vs-fine-tuned eval table
from Module 7. ``build_model_card`` assembles that card offline; the ``push_*`` helpers upload (a
``live`` concern needing HF_TOKEN).
"""
from __future__ import annotations

BASE_MODEL = "Qwen/Qwen3-4B-Base"
DATASET = "argilla/Synth-APIGen-v0.1"


def _render_eval_table(comparison: dict) -> str:
    """Render compare_base_vs_finetuned() output as a markdown table for the card."""
    rows = ["| Metric | Base | Anvil (fine-tuned) |", "|---|---|---|"]
    keys = [k for k in ("valid_json", "fn_acc", "arg_match", "abstention") if k in comparison["base"]]
    for k in keys:
        b, f = comparison["base"].get(k), comparison["finetuned"].get(k)
        fmt = lambda v: "—" if v is None else f"{v:.3f}"
        rows.append(f"| {k} | {fmt(b)} | {fmt(f)} |")
    return "\n".join(rows)


def build_model_card(repo_id: str, *, comparison: dict | None = None, stage: str = "sft",
                     base_model: str = BASE_MODEL, dataset: str = DATASET,
                     library: str = "peft") -> str:
    """Build Anvil's full model card (YAML front matter + body). Pure string — testable offline."""
    front_matter = "\n".join([
        "---",
        f"base_model: {base_model}",
        "license: apache-2.0",
        f"library_name: {library}",
        f"datasets:\n  - {dataset}",
        "pipeline_tag: text-generation",
        "tags:",
        "  - tool-calling",
        "  - function-calling",
        "  - qwen3",
        "  - fine-tuning-in-production",
        f"  - anvil-{stage}",
        "---",
    ])
    eval_section = (f"\n## Evaluation (base vs fine-tuned)\n\n{_render_eval_table(comparison)}\n"
                    if comparison else "")
    body = f"""
# Anvil ({stage}) — a Qwen3-4B tool-calling specialist

Anvil is `{base_model}` fine-tuned into a tool-calling / structured-output specialist, built end to
end in the **Fine-Tuning in Production** course. Given a user request and a set of tools, it emits a
valid `<tool_call>` (or correctly declines when no tool fits).

- **Base model:** [`{base_model}`](https://huggingface.co/{base_model}) (Apache-2.0)
- **Data:** [`{dataset}`](https://huggingface.co/datasets/{dataset}) (Apache-2.0)
- **Stage:** `{stage}` (SFT → LoRA/QLoRA → DPO → GRPO; see the course for the full pipeline)
- **License:** Apache-2.0 (inherited from the base — republish freely)
{eval_section}
## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("{repo_id}")
model = AutoModelForCausalLM.from_pretrained("{repo_id}")
messages = [{{"role": "user", "content": "What's the weather in Paris?"}}]
tools = [{{"type": "function", "function": {{"name": "get_weather",
          "parameters": {{"type": "object", "properties": {{"city": {{"type": "string"}}}}}}}}}}]
prompt = tok.apply_chat_template(messages, tools=tools, add_generation_prompt=True, tokenize=False)
```

## Limitations

Anvil is a *specialist*: it is tuned for tool-calling, not open-ended chat, and inherits the base
model's knowledge cutoff. Always validate tool calls before executing them.
"""
    return front_matter + "\n" + body


def reproducibility_manifest(seed: int = 0) -> dict:
    """The facts that make a published run reproducible: pinned stack + seed + dataset (decision F14)."""
    import importlib

    versions = {}
    for lib in ("trl", "peft", "transformers", "datasets", "accelerate", "torch"):
        try:
            versions[lib] = importlib.import_module(lib).__version__
        except Exception:
            versions[lib] = "not-installed"
    return {"seed": seed, "base_model": BASE_MODEL, "dataset": DATASET, "versions": versions}


def push_model(model_dir: str, repo_id: str, *, card: str | None = None, private: bool = False) -> str:
    """Upload a model/adapter folder to the Hub and write its model card (``live``: needs HF_TOKEN)."""
    import os
    import pathlib

    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(repo_id, exist_ok=True, private=private)
    if card:
        pathlib.Path(model_dir, "README.md").write_text(card)
    api.upload_folder(folder_path=model_dir, repo_id=repo_id)
    return f"https://huggingface.co/{repo_id}"
