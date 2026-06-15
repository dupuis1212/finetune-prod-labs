"""Module 10 smoke tests — GRPO + verifiable rewards (RLVR).

Offline (no GPU, no network): we unit-test the verifiable reward on known completions (a perfect call
scores 1.0, a wrong name less, prose 0.0, correct abstention 1.0), then run a real 2-step
``GRPOTrainer`` on the tiny model with ``use_vllm=False``. Confirms the reward contract
(``reward_funcs=[reward_fn]``) and the GRPO loop.

Run from the repo root: ``uv run pytest module-10/tests/``
"""
from __future__ import annotations

import json
import pathlib
import sys

# Bind to THIS module's `anvil` package (see repo-root conftest.py).
MODULE_DIR = pathlib.Path(__file__).resolve().parents[1]
for _name in [n for n in list(sys.modules) if n == "anvil" or n.startswith("anvil.")]:
    del sys.modules[_name]
sys.path.insert(0, str(MODULE_DIR))

from anvil import data  # noqa: E402
from anvil.train_grpo import reward_fn, train_grpo  # noqa: E402

GOLD = json.dumps([{"name": "get_weather", "arguments": {"city": "Paris"}}])
PERFECT = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'
WRONG_NAME = '<tool_call>\n{"name": "get_time", "arguments": {"city": "Paris"}}\n</tool_call>'
PROSE = "The weather is nice today."


def test_reward_orders_outputs_correctly():
    r = reward_fn([PERFECT, WRONG_NAME, PROSE], gold=[GOLD, GOLD, GOLD])
    assert r[0] == 1.0                # perfect call
    assert 0.0 < r[1] < 1.0           # valid call, wrong name -> partial
    assert r[2] == 0.0                # no call at all
    assert r[0] > r[1] > r[2]         # the gradient GRPO follows


def test_reward_rewards_correct_abstention():
    empty = json.dumps([])
    assert reward_fn([PROSE], gold=[empty]) == [1.0]      # correctly made no call
    assert reward_fn([PERFECT], gold=[empty]) == [0.0]    # wrongly called a tool


def test_grpo_dataset_shape(tiny_tokenizer):
    ds = data.make_grpo_dataset("train", tiny_tokenizer, limit=8)
    assert set(ds.column_names) == {"prompt", "gold"}


def test_grpo_trains_offline_on_tiny(tmp_path):
    trainer = train_grpo(
        tier="tiny", use_lora=False, data_limit=8, output_dir=str(tmp_path / "grpo"),
        bf16=False, max_steps=2, num_generations=2, per_device_train_batch_size=2,
        gradient_accumulation_steps=1, max_completion_length=8, logging_steps=1, save_strategy="no",
    )
    assert trainer.state.global_step == 2
    assert any("reward" in h for h in trainer.state.log_history)
