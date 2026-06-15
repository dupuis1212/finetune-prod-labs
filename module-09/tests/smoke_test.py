"""Module 9 smoke tests — the DPO family (ORPO, KTO, SimPO).

Offline (no GPU, no network): we run a real 2-step run of each method on the tiny model, plus check
KTO's binary dataset shape. Confirms the experimental imports resolve (ORPO/CPO in trl.experimental;
KTO is top-level but emits a migration FutureWarning — not bedrock-stable) and each trainer works.

Run from the repo root: ``uv run pytest module-09/tests/``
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

from anvil import data  # noqa: E402
from anvil.train_dpo import PREFERENCE_METHODS, train_preference  # noqa: E402


def test_kto_dataset_is_binary_labeled(tiny_tokenizer):
    ds = data.make_kto_dataset("train", tiny_tokenizer, limit=20)
    assert set(ds.column_names) == {"prompt", "completion", "label"}
    labels = set(ds["label"])
    assert labels == {True, False}  # both desirable and undesirable present


def test_bad_method_is_rejected():
    with pytest.raises(ValueError, match="method must be one of"):
        train_preference("ppo")


@pytest.mark.parametrize("method", ["orpo", "kto", "simpo"])
def test_family_method_trains_offline(method, tmp_path):
    trainer = train_preference(
        method, tier="tiny", use_lora=False, data_limit=30,
        output_dir=str(tmp_path / method), bf16=False, max_steps=2,
        per_device_train_batch_size=2, gradient_accumulation_steps=1,
        logging_steps=1, save_strategy="no",
    )
    assert trainer.state.global_step == 2


def test_methods_listed():
    assert set(PREFERENCE_METHODS) == {"dpo", "orpo", "kto", "simpo"}
