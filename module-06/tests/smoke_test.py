"""Module 6 smoke tests — Unsloth (accelerator) and Axolotl (config-as-code).

Both Unsloth and Axolotl need a CUDA GPU and aren't installed by default. Offline we verify the
vendor-neutral plumbing: asking for the ``unsloth`` tier without Unsloth gives a clear, actionable
error (not an obscure ImportError), and the Axolotl recipe is valid config-as-code that matches the
plain-TRL run (same base model, QLoRA, LoRA rank, completion-only loss). The real accelerated run is
a ``gpu`` test.

Run from the repo root: ``uv run pytest module-06/tests/``
"""
from __future__ import annotations

import pathlib
import sys

import pytest

# Bind to THIS module's `anvil` package (see repo-root conftest.py).
MODULE_DIR = pathlib.Path(__file__).resolve().parents[1]
for _name in [n for n in list(sys.modules) if n == "anvil" or n.startswith("anvil.")]:
    del sys.modules[_name]
sys.path.insert(0, str(MODULE_DIR))

from anvil import config  # noqa: E402


def test_unsloth_tier_gives_actionable_error_when_absent():
    try:
        import unsloth  # noqa: F401
        pytest.skip("Unsloth installed — accelerated path covered by the gpu test")
    except ImportError:
        pass
    with pytest.raises(RuntimeError, match=r"unsloth"):
        config.get_model_and_tokenizer("unsloth")


def test_axolotl_recipe_matches_the_trl_run():
    import yaml
    recipe = yaml.safe_load((MODULE_DIR / "configs" / "anvil-qlora.yml").read_text())
    assert recipe["base_model"] == config.MODEL_ID          # same base as the TRL path
    assert recipe["adapter"] == "qlora" and recipe["load_in_4bit"] is True
    assert recipe["lora_r"] == config.lora_config().r       # same LoRA rank
    assert recipe["train_on_inputs"] is False               # completion-only loss
    assert "tools" in recipe["datasets"][0]["field_tools"]  # tools are formatted in
    # the recipe must point at a data file that actually exists and carries the column it declares,
    # so `axolotl train configs/anvil-qlora.yml` would really load (this caught a messages/path bug).
    import json
    ds = recipe["datasets"][0]
    data_path = (MODULE_DIR / "configs" / ds["path"]).resolve()
    assert data_path.exists(), f"recipe points at a missing data file: {data_path}"
    first = json.loads(data_path.read_text().splitlines()[0])
    assert ds["field_messages"] in first and ds["field_tools"] in first


def test_unsloth_tier_routes_separately():
    # 'unsloth' must not fall through to the generic loader (it uses FastLanguageModel).
    import inspect
    src = inspect.getsource(config.get_model_and_tokenizer)
    assert "_load_unsloth" in src
