"""Anvil, end to end (Module 15 capstone) — one reproducible run from data to a merged, evaluated model.

This chains the whole course into a single function: SFT → (optional DPO/GRPO) → merge → evaluate
base-vs-fine-tuned. It's the ``make anvil`` of the labs. On a free T4 you'd run it with
``tier="qlora"``; the offline smoke test runs the same code on the tiny fixture in a couple of steps.

Run it: ``uv run --env-file .env python -m anvil.pipeline``
"""
from __future__ import annotations

import pathlib

from . import config, eval as ev, merge
from .train_dpo import train_dpo
from .train_grpo import train_grpo
from .train_sft import train_sft


def run_pipeline(*, tier: str = "qlora", stages: tuple[str, ...] = ("sft", "dpo"),
                 data_limit: int | None = None, eval_limit: int = 100,
                 eval_max_new_tokens: int = 128,
                 output_root: str = "outputs/anvil", **train_overrides) -> dict:
    """Run Anvil's pipeline and return a summary (stages run, final model dir, base-vs-tuned eval)."""
    from transformers import AutoModelForCausalLM

    from . import data

    root = pathlib.Path(output_root)
    summary: dict = {"stages": [], "tier": tier, "model_dir": None, "eval": None}

    # 1) SFT — teach the format
    sft_dir = str(root / "sft")
    train_sft(tier=tier, use_lora=True, data_limit=data_limit, output_dir=sft_dir, **train_overrides)
    summary["stages"].append("sft")
    adapter = sft_dir

    # 2) Preference / RL refinements (optional)
    if "dpo" in stages:
        dpo_dir = str(root / "dpo")
        train_dpo(tier=tier, use_lora=True, data_limit=data_limit, output_dir=dpo_dir,
                  **train_overrides)
        summary["stages"].append("dpo")
        adapter = dpo_dir
    if "grpo" in stages:
        grpo_dir = str(root / "grpo")
        train_grpo(tier=tier, use_lora=True, data_limit=data_limit, output_dir=grpo_dir,
                   **{k: v for k, v in train_overrides.items() if k != "per_device_train_batch_size"})
        summary["stages"].append("grpo")
        adapter = grpo_dir

    # 3) Merge the final adapter into standalone weights (deploy-ready)
    merged_dir = str(root / "merged")
    merge.merge_adapter(adapter, merged_dir, base_tier=tier)
    summary["model_dir"] = merged_dir

    # 4) Evaluate base vs fine-tuned on a held-out split (the model-card table)
    load_tier = "full" if tier == "qlora" else tier
    base, tokenizer = config.get_model_and_tokenizer(load_tier)
    tuned = AutoModelForCausalLM.from_pretrained(merged_dir, local_files_only=True)
    eval_rows = data.load_rows("eval", limit=eval_limit)
    summary["eval"] = ev.compare_base_vs_finetuned(base, tuned, tokenizer, eval_rows,
                                                   max_new_tokens=eval_max_new_tokens)
    return summary


def main() -> None:
    summary = run_pipeline(tier="qlora", stages=("sft", "dpo"))
    print(f"Anvil pipeline complete. Stages: {summary['stages']}")
    print(f"Final model: {summary['model_dir']}")
    print(f"Eval (base vs fine-tuned): {summary['eval']}")


if __name__ == "__main__":
    main()
