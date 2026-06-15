"""Module 5 smoke tests — QLoRA (make Anvil fit a free GPU).

The 4-bit kernels are CUDA-only, so the *real* QLoRA load is a ``gpu`` test (skipped without a GPU).
Offline we verify the part that needs no GPU: the bitsandbytes config is built correctly (NF4 +
double quant + bf16 compute), and that asking for an unknown tier fails clearly. We also re-confirm
LoRA still trains on the tiny fixture (QLoRA = this LoRA, on a 4-bit base).

Run from the repo root: ``uv run pytest module-05/tests/``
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
from anvil.train_sft import train_sft  # noqa: E402


def test_bnb_config_is_nf4_double_quant():
    import torch
    bnb = config.qlora_bnb_config()
    assert bnb.load_in_4bit is True
    assert bnb.bnb_4bit_quant_type == "nf4"
    assert bnb.bnb_4bit_use_double_quant is True
    assert bnb.bnb_4bit_compute_dtype == torch.bfloat16


def test_default_tier_is_qlora():
    import inspect
    sig = inspect.signature(config.get_model_and_tokenizer)
    assert sig.parameters["tier"].default == "qlora"


def test_unknown_tier_is_clear_error():
    with pytest.raises(ValueError, match="Unknown tier"):
        config.get_model_and_tokenizer("nope")


def test_lora_still_trains_offline(tmp_path):
    # QLoRA is exactly this LoRA run, but on a 4-bit base. On CPU we exercise the LoRA half.
    trainer = train_sft(tier="tiny", use_lora=True, data_limit=6, output_dir=str(tmp_path / "q"),
                        bf16=False, max_steps=2, per_device_train_batch_size=2,
                        gradient_accumulation_steps=1, logging_steps=1, save_strategy="no")
    assert trainer.state.global_step == 2


@pytest.mark.gpu
def test_qlora_loads_4bit_on_gpu():
    model, tok = config.get_model_and_tokenizer("qlora")
    assert tok.pad_token is not None
    assert model is not None
