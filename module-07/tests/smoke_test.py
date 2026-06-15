"""Module 7 smoke tests — task-grounded evaluation.

Offline (no GPU, no network): we test the metric logic on hand-built predictions (where we KNOW the
right score) and run ``evaluate`` / ``compare_base_vs_finetuned`` end to end on the tiny fixture (the
numbers are meaningless on a random model — we assert the *shape* and ranges, not the quality). The
LLM-judge is a ``live`` concern (needs an API key) and isn't exercised here.

Run from the repo root: ``uv run pytest module-07/tests/``
"""
from __future__ import annotations

import pathlib
import sys

# Bind to THIS module's `anvil` package (see repo-root conftest.py).
MODULE_DIR = pathlib.Path(__file__).resolve().parents[1]
for _name in [n for n in list(sys.modules) if n == "anvil" or n.startswith("anvil.")]:
    del sys.modules[_name]
sys.path.insert(0, str(MODULE_DIR))

from anvil import eval as ev  # noqa: E402

GOLD = [{"name": "get_weather", "arguments": {"city": "Paris"}}]
GOOD = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'
WRONG_NAME = '<tool_call>\n{"name": "get_time", "arguments": {"city": "Paris"}}\n</tool_call>'
WRONG_ARG = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Lyon"}}\n</tool_call>'
PROSE = "Sure, the weather in Paris is sunny today!"


def test_parse_tool_calls_formats():
    assert ev.parse_tool_calls(GOOD) == [{"name": "get_weather", "arguments": {"city": "Paris"}}]
    # OpenAI shape with stringified arguments
    oai = '{"function": {"name": "get_weather", "arguments": "{\\"city\\": \\"Paris\\"}"}}'
    assert ev.parse_tool_calls(oai) == [{"name": "get_weather", "arguments": {"city": "Paris"}}]
    assert ev.parse_tool_calls(PROSE) == []


def test_metrics_score_as_expected():
    assert ev.tool_call_valid_json(GOOD) and not ev.tool_call_valid_json(PROSE)
    assert ev.function_name_accuracy(GOOD, GOLD) == 1.0
    assert ev.function_name_accuracy(WRONG_NAME, GOLD) == 0.0
    assert ev.argument_match(GOOD, GOLD) == 1.0
    assert ev.argument_match(WRONG_ARG, GOLD) == 0.0          # right name, wrong value
    assert ev.function_name_accuracy(WRONG_ARG, GOLD) == 1.0  # ...but the name is right


def test_negative_examples_reward_abstention():
    # gold is None (a negative): success = NOT calling a tool
    assert ev.function_name_accuracy(PROSE, None) == 1.0
    assert ev.function_name_accuracy(GOOD, None) == 0.0
    assert ev.argument_match(PROSE, None) == 1.0


def test_evaluate_shape_offline(tiny_model, tiny_tokenizer, sample_rows):
    metrics = ev.evaluate(tiny_model(), tiny_tokenizer, sample_rows, max_new_tokens=8)
    assert set(metrics) == {"valid_json", "fn_acc", "arg_match", "abstention", "n"}
    assert metrics["n"] == len(sample_rows)
    assert 0.0 <= metrics["fn_acc"] <= 1.0 and 0.0 <= metrics["arg_match"] <= 1.0


def test_compare_base_vs_finetuned_shape(tiny_model, tiny_tokenizer, sample_rows):
    table = ev.compare_base_vs_finetuned(tiny_model(), tiny_model(), tiny_tokenizer,
                                         sample_rows[:3], max_new_tokens=8)
    assert set(table) == {"base", "finetuned"}
    assert "fn_acc" in table["base"] and "fn_acc" in table["finetuned"]


def test_anti_forgetting_probe_offline(tiny_model, tiny_tokenizer):
    score = ev.anti_forgetting_probe(tiny_model(), tiny_tokenizer)
    assert 0.0 <= score <= 1.0
