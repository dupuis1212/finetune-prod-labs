"""Module 11 smoke tests — model merging.

Offline (no GPU, no network): train a tiny LoRA adapter, fold it into the base with
``merge_adapter`` (the result must have NO PEFT/LoRA layers and still generate), and re-evaluate it
(merging shouldn't change behavior). Plus: the mergekit configs (SLERP for two, TIES for three+) are
generated correctly. The real mergekit run needs the ``[merge]`` extra — not exercised here.

Run from the repo root: ``uv run pytest module-11/tests/``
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

from anvil import eval as ev, merge  # noqa: E402
from anvil.train_sft import train_sft  # noqa: E402


def test_merge_adapter_removes_lora_and_generates(tmp_path, tiny_tokenizer, sample_rows):
    adapter = tmp_path / "adapter"
    train_sft(tier="tiny", use_lora=True, data_limit=6, output_dir=str(adapter),
              bf16=False, max_steps=2, per_device_train_batch_size=2, save_strategy="no")
    merged_model, _ = merge.merge_adapter(str(adapter), str(tmp_path / "merged"), base_tier="tiny")
    # no PEFT/LoRA modules survive a merge_and_unload
    assert not any("lora" in name.lower() for name, _ in merged_model.named_modules())
    assert (tmp_path / "merged" / "config.json").exists()
    # still produces output (re-eval path from Module 7 works on the merged model)
    metrics = ev.evaluate(merged_model, tiny_tokenizer, sample_rows[:2], max_new_tokens=8)
    assert metrics["n"] == 2


def test_slerp_config_two_models(tmp_path):
    out = tmp_path / "slerp.yml"
    cfg = merge.write_mergekit_config(["anvil-sft", "anvil-dpo"], str(out), method="slerp")
    assert cfg["merge_method"] == "slerp" and out.exists()
    assert cfg["parameters"]["t"] == 0.5
    with pytest.raises(ValueError, match="exactly two"):
        merge.write_mergekit_config(["a", "b", "c"], str(out), method="slerp")


def test_ties_config_three_models(tmp_path):
    cfg = merge.write_mergekit_config(["a", "b", "c"], str(tmp_path / "ties.yml"),
                                      method="ties", base_model="base")
    assert cfg["merge_method"] == "ties" and cfg["base_model"] == "base"
    assert len(cfg["models"]) == 3
    assert all("density" in m["parameters"] for m in cfg["models"])
