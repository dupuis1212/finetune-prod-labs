"""Module 1 smoke tests — Anvil's baseline.

Offline (no GPU, no network, no HF_TOKEN): we run the baseline harness on the tiny fixture model and
check the *plumbing* — that ``run_baseline`` returns well-formed verdict dicts, that the qualitative
``looks_like_tool_call`` detector behaves, and that ``summarize`` reports the score. We do NOT assert
the model succeeds (a random tiny model won't, just like the real base model won't).

One ``live`` test loads the real ``Qwen/Qwen3-4B-Base`` to reproduce the article's baseline — it is
skipped unless ANVIL_LIVE_TESTS=1 and HF_TOKEN is set (live budget: one model download, no API cost).

Run from the repo root: ``uv run pytest module-01/tests/``
"""
from __future__ import annotations

import os
import pathlib
import sys

import pytest

# Bind to THIS module's `anvil` package even in the cumulative suite (see repo-root conftest.py).
MODULE_DIR = pathlib.Path(__file__).resolve().parents[1]
for _name in [n for n in list(sys.modules) if n == "anvil" or n.startswith("anvil.")]:
    del sys.modules[_name]
sys.path.insert(0, str(MODULE_DIR))

from anvil.baseline import (  # noqa: E402
    BASELINE_EXAMPLES,
    build_naive_prompt,
    looks_like_tool_call,
    run_baseline,
    summarize,
)


def test_looks_like_tool_call_detector():
    assert looks_like_tool_call('{"name": "get_weather", "arguments": {"city": "Paris"}}')
    assert looks_like_tool_call('<tool_call>\n{"name": "x"}\n</tool_call>')
    assert not looks_like_tool_call("Sure! The weather is sunny and warm today.")
    assert not looks_like_tool_call("")


def test_naive_prompt_includes_query_and_tools():
    prompt = build_naive_prompt(BASELINE_EXAMPLES[0])
    assert "weather in Paris" in prompt
    assert "get_weather" in prompt
    assert "apply_chat_template" not in prompt  # Module 1 is deliberately template-free


def test_run_baseline_offline_returns_verdicts(tiny_model, tiny_tokenizer):
    results = run_baseline(tiny_model(), tiny_tokenizer, examples=BASELINE_EXAMPLES[:2],
                           max_new_tokens=8)
    assert len(results) == 2
    for r in results:
        assert set(r) == {"query", "raw_output", "tool_call_parseable"}
        assert isinstance(r["raw_output"], str)
        assert isinstance(r["tool_call_parseable"], bool)
    msg = summarize(results)
    assert "gap the course closes" in msg


@pytest.mark.live
def test_baseline_live_qwen3():
    assert os.environ.get("HF_TOKEN"), "live test needs HF_TOKEN"
    from anvil.baseline import MODEL_ID, load_base_model
    model, tokenizer = load_base_model(MODEL_ID)
    results = run_baseline(model, tokenizer, examples=BASELINE_EXAMPLES[:1], max_new_tokens=64)
    assert len(results) == 1 and isinstance(results[0]["raw_output"], str)
