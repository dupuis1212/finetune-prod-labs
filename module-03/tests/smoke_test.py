"""Module 3 smoke tests — Anvil's first SFT.

Offline (no GPU, no network): we run a real 2-step ``SFTTrainer`` on the tiny fixture over a handful
of Anvil examples and confirm the loop completes and writes a model. This verifies the SFT plumbing
(TRL v1 idioms: ``processing_class``, ``max_length``, config-not-Trainer fields, completion-only
loss) — not model quality, which needs a real GPU run (the article reproduces that).

Run from the repo root: ``uv run pytest module-03/tests/``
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


def test_factory_tiny_has_pad_token():
    model, tok = config.get_model_and_tokenizer("tiny")
    assert tok.pad_token is not None
    assert model.config.vocab_size == tok.vocab_size or model.config.vocab_size >= tok.vocab_size


def test_sft_args_uses_v1_idioms():
    args = config.sft_args(output_dir="/tmp/anvil_args")
    assert hasattr(args, "max_length")            # TRL v1
    assert not hasattr(args, "max_seq_length")    # the removed idiom must not exist
    assert args.completion_only_loss is True


def test_sft_trains_offline_on_tiny(tmp_path):
    trainer = train_sft(
        tier="tiny", use_lora=False, data_limit=8, output_dir=str(tmp_path / "sft"),
        # CPU-friendly overrides for the smoke test:
        bf16=False, max_steps=2, per_device_train_batch_size=2,
        gradient_accumulation_steps=1, logging_steps=1, save_strategy="no",
    )
    assert trainer.state.global_step == 2
    assert any("loss" in h for h in trainer.state.log_history)
    assert (tmp_path / "sft").exists()  # save_model wrote the model


def test_use_lora_without_lora_config_is_a_clear_error(tmp_path):
    import pytest
    if hasattr(config, "lora_config"):
        pytest.skip("lora_config present (module 4+) — LoRA path covered there")
    with pytest.raises(RuntimeError, match="Module 4"):
        train_sft(tier="tiny", use_lora=True, data_limit=4, output_dir=str(tmp_path / "x"),
                  bf16=False, max_steps=1, per_device_train_batch_size=2, save_strategy="no")
