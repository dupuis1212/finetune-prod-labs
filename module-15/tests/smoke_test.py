"""Module 15 smoke tests — the capstone pipeline, end to end.

Offline (no GPU, no network): run the whole pipeline on the tiny fixture — SFT → merge → base-vs-
fine-tuned eval — in 2 steps, and confirm the summary is well-formed and a deploy-ready merged model
was written. This exercises every layer the course built, wired together.

Run from the repo root: ``uv run pytest module-15/tests/``
"""
from __future__ import annotations

import pathlib
import sys

# Bind to THIS module's `anvil` package (see repo-root conftest.py).
MODULE_DIR = pathlib.Path(__file__).resolve().parents[1]
for _name in [n for n in list(sys.modules) if n == "anvil" or n.startswith("anvil.")]:
    del sys.modules[_name]
sys.path.insert(0, str(MODULE_DIR))

from anvil.pipeline import run_pipeline  # noqa: E402


def test_pipeline_sft_merge_eval_offline(tmp_path):
    summary = run_pipeline(
        tier="tiny", stages=("sft",), data_limit=8, eval_limit=4, eval_max_new_tokens=8,
        output_root=str(tmp_path / "anvil"),
        bf16=False, max_steps=2, per_device_train_batch_size=2,
        gradient_accumulation_steps=1, logging_steps=1, save_strategy="no",
    )
    assert summary["stages"] == ["sft"]
    assert pathlib.Path(summary["model_dir"], "config.json").exists()   # deploy-ready merged weights
    assert set(summary["eval"]) == {"base", "finetuned"}
    assert summary["eval"]["finetuned"]["n"] == 4


def test_pipeline_runs_sft_then_dpo(tmp_path):
    summary = run_pipeline(
        tier="tiny", stages=("sft", "dpo"), data_limit=30, eval_limit=3, eval_max_new_tokens=8,
        output_root=str(tmp_path / "anvil2"),
        bf16=False, max_steps=2, per_device_train_batch_size=2,
        gradient_accumulation_steps=1, logging_steps=1, save_strategy="no",
    )
    assert summary["stages"] == ["sft", "dpo"]
    assert pathlib.Path(summary["model_dir"], "config.json").exists()
