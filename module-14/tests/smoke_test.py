"""Module 14 smoke tests — publishing & reproducibility.

Offline (no GPU, no network, no token): we build Anvil's model card and check it carries the
``base_model:`` link, the license, and the rendered base-vs-fine-tuned table, and that the
reproducibility manifest pins the stack. The actual ``push_model`` upload is a ``live`` test.

Run from the repo root: ``uv run pytest module-14/tests/``
"""
from __future__ import annotations

import pathlib
import sys

# Bind to THIS module's `anvil` package (see repo-root conftest.py).
MODULE_DIR = pathlib.Path(__file__).resolve().parents[1]
for _name in [n for n in list(sys.modules) if n == "anvil" or n.startswith("anvil.")]:
    del sys.modules[_name]
sys.path.insert(0, str(MODULE_DIR))

from anvil import hub  # noqa: E402

COMPARISON = {
    "base": {"valid_json": 0.10, "fn_acc": 0.12, "arg_match": 0.05, "abstention": 0.40, "n": 200},
    "finetuned": {"valid_json": 0.98, "fn_acc": 0.93, "arg_match": 0.88, "abstention": 0.85, "n": 200},
}


def test_model_card_links_base_and_license():
    card = hub.build_model_card("dupuis1212/anvil-qwen3-4b-sft", stage="sft")
    assert "base_model: Qwen/Qwen3-4B-Base" in card
    assert "license: apache-2.0" in card
    assert "apply_chat_template" in card           # usage shows the right idiom
    assert "anvil-sft" in card


def test_model_card_renders_eval_table():
    card = hub.build_model_card("dupuis1212/anvil-qwen3-4b-dpo", comparison=COMPARISON, stage="dpo")
    assert "Evaluation (base vs fine-tuned)" in card
    assert "0.930" in card and "0.120" in card     # finetuned + base fn_acc rendered


def test_reproducibility_manifest_pins_stack():
    man = hub.reproducibility_manifest(seed=0)
    assert man["base_model"] == "Qwen/Qwen3-4B-Base"
    assert man["versions"]["trl"].startswith("1.")    # the pinned TRL 1.x line
    assert man["seed"] == 0
