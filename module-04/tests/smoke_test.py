"""Module 4 smoke tests — LoRA (train ~1% of the weights).

Offline (no GPU, no network): we run a real 2-step LoRA SFT on the tiny fixture and confirm the
adapter wraps the model (trainable params are a small fraction of the total) and that only an adapter
is saved. Verifies the PEFT plumbing — `lora_config` + `peft_config=` path through SFTTrainer.

Run from the repo root: ``uv run pytest module-04/tests/``
"""
from __future__ import annotations

import pathlib
import sys

# Bind to THIS module's `anvil` package (see repo-root conftest.py).
MODULE_DIR = pathlib.Path(__file__).resolve().parents[1]
for _name in [n for n in list(sys.modules) if n == "anvil" or n.startswith("anvil.")]:
    del sys.modules[_name]
sys.path.insert(0, str(MODULE_DIR))

from anvil import config  # noqa: E402
from anvil.train_sft import train_sft  # noqa: E402


def test_lora_config_fields():
    lc = config.lora_config()
    assert lc.r == 16 and lc.lora_alpha == 32
    assert lc.target_modules == "all-linear"
    assert lc.task_type == "CAUSAL_LM"


def test_lora_trains_a_small_fraction_offline(tmp_path):
    trainer = train_sft(
        tier="tiny", use_lora=True, data_limit=8, output_dir=str(tmp_path / "lora"),
        bf16=False, max_steps=2, per_device_train_batch_size=2,
        gradient_accumulation_steps=1, logging_steps=1, save_strategy="no",
    )
    model = trainer.model
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    assert 0 < trainable < total          # the base is frozen; only the adapter trains
    assert trainable / total < 0.5         # a small fraction (tiny model => loose bound)
    assert trainer.state.global_step == 2


def test_lora_saves_only_an_adapter(tmp_path):
    out = tmp_path / "adapter"
    train_sft(tier="tiny", use_lora=True, data_limit=4, output_dir=str(out),
              bf16=False, max_steps=1, per_device_train_batch_size=2, save_strategy="no")
    # train_sft calls save_model(output_dir): a LoRA run writes an adapter, not full weights.
    assert (out / "adapter_config.json").exists()
