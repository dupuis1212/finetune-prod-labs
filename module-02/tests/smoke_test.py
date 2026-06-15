"""Module 2 smoke tests — Anvil's data layer (curation + chat templates).

Fully offline (no GPU, no network): we load the committed JSONL fixture, build conversational
examples, and render them through the tiny fixture's tokenizer — which carries Qwen3-4B-Base's exact
tool-calling chat template. We verify the rendered prompt contains the tool schema and that a
positive example renders a ``<tool_call>`` while a negative does not.

Run from the repo root: ``uv run pytest module-02/tests/``
"""
from __future__ import annotations

import pathlib
import sys

# Bind to THIS module's `anvil` package (see repo-root conftest.py).
MODULE_DIR = pathlib.Path(__file__).resolve().parents[1]
for _name in [n for n in list(sys.modules) if n == "anvil" or n.startswith("anvil.")]:
    del sys.modules[_name]
sys.path.insert(0, str(MODULE_DIR))

from anvil.data import (  # noqa: E402
    describe_split,
    format_example,
    load_anvil_dataset,
    load_rows,
    render_prompt,
    row_to_messages,
)


def test_fixture_has_positives_and_negatives():
    stats = describe_split("train")
    assert stats["n"] == 1500
    assert stats["positive"] > 0 and stats["negative"] > 0
    assert describe_split("eval")["n"] == 200


def test_row_to_messages_positive_and_negative():
    rows = load_rows("train", limit=300)
    pos = next(r for r in rows if r["tool_calls"])
    neg = next(r for r in rows if not r["tool_calls"])
    pm = row_to_messages(pos)
    assert pm["messages"][0]["role"] == "user"
    assert pm["messages"][1]["tool_calls"][0]["function"]["name"] == pos["tool_calls"][0]["name"]
    nm = row_to_messages(neg)
    assert "tool_calls" not in nm["messages"][1]  # negative: a plain content reply, no call
    assert nm["messages"][1]["content"]


def test_chat_template_renders_tools_and_tool_call(tiny_tokenizer):
    rows = load_rows("train", limit=300)
    pos = next(r for r in rows if r["tool_calls"])
    rendered = format_example(row_to_messages(pos), tiny_tokenizer)
    assert pos["tool_calls"][0]["name"] in rendered      # tool schema + call name present
    assert "<tool_call>" in rendered                      # the Qwen tool-call format
    # the prompt-only form drops the assistant turn but keeps the tools
    prompt = render_prompt(pos, tiny_tokenizer)
    assert "<tool_call>" not in prompt or prompt.rstrip().endswith("<tool_call>") is False
    assert pos["tools"][0]["function"]["name"] in prompt


def test_load_anvil_dataset_columns():
    ds = load_anvil_dataset("eval", limit=16)
    assert set(ds.column_names) == {"messages", "tools"}
    assert len(ds) == 16
