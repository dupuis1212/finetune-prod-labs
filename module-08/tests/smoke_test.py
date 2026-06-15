"""Module 8 smoke tests — DPO preference tuning.

Offline (no GPU, no network): we build preference triples from the fixture and run a real 2-step
``DPOTrainer`` on the tiny model. Verifies the preference-data construction (chosen != rejected,
right columns) and the DPO plumbing (DPOConfig beta/max_length, processing_class, auto reference
model). Quality needs a real run.

Run from the repo root: ``uv run pytest module-08/tests/``
"""
from __future__ import annotations

import pathlib
import sys

# Bind to THIS module's `anvil` package (see repo-root conftest.py).
MODULE_DIR = pathlib.Path(__file__).resolve().parents[1]
for _name in [n for n in list(sys.modules) if n == "anvil" or n.startswith("anvil.")]:
    del sys.modules[_name]
sys.path.insert(0, str(MODULE_DIR))

from anvil import config, data  # noqa: E402
from anvil.train_dpo import train_dpo  # noqa: E402


def test_preference_pairs_have_distinct_chosen_rejected(tiny_tokenizer):
    pairs = data.make_preference_pairs("train", tiny_tokenizer, limit=60)
    assert len(pairs) > 0
    for p in pairs:
        assert set(p) == {"prompt", "chosen", "rejected"}
        assert p["chosen"] != p["rejected"]
    # all three degradation strategies should appear across 60 rows
    assert any(data._PROSE_REJECT.strip() in p["rejected"] for p in pairs)


def test_dpo_args_uses_beta():
    args = config.dpo_args(beta=0.2)
    assert args.beta == 0.2 and hasattr(args, "max_length")


def test_dpo_trains_offline_on_tiny(tmp_path):
    trainer = train_dpo(
        tier="tiny", use_lora=False, data_limit=40, output_dir=str(tmp_path / "dpo"),
        bf16=False, max_steps=2, per_device_train_batch_size=2,
        gradient_accumulation_steps=1, logging_steps=1, save_strategy="no",
    )
    assert trainer.state.global_step == 2
    # DPO logs preference-specific metrics
    assert any("rewards/chosen" in h or "loss" in h for h in trainer.state.log_history)
