"""Module 13 smoke tests — serving.

Offline (no GPU, no running server): we verify the command/Modelfile/env construction and the
OpenAI-compatible tool-call payload. The actual server calls and latency benchmark are ``serve``
tests (need a running vLLM/Ollama/TGI).

Run from the repo root: ``uv run pytest module-13/tests/``
"""
from __future__ import annotations

import pathlib
import sys

# Bind to THIS module's `anvil` package (see repo-root conftest.py).
MODULE_DIR = pathlib.Path(__file__).resolve().parents[1]
for _name in [n for n in list(sys.modules) if n == "anvil" or n.startswith("anvil.")]:
    del sys.modules[_name]
sys.path.insert(0, str(MODULE_DIR))

from anvil import serve  # noqa: E402

TOOLS = [{"type": "function", "function": {"name": "get_weather",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]


def test_vllm_command_serves_adapter_when_given():
    base = serve.vllm_serve_command("Qwen/Qwen3-4B-Base")
    assert "--enable-lora" not in base                       # no adapter -> serve base directly
    with_adapter = serve.vllm_serve_command("Qwen/Qwen3-4B-Base", adapter_path="anvil-sft")
    assert "--enable-lora" in with_adapter
    assert "anvil=anvil-sft" in with_adapter


def test_ollama_modelfile_points_at_gguf():
    mf = serve.ollama_modelfile("./anvil-q4_k_m.gguf")
    assert mf.startswith("FROM ./anvil-q4_k_m.gguf")
    assert "<|im_end|>" in mf


def test_tgi_multi_lora_env():
    env = serve.tgi_env({"anvil-sft": "/m/sft", "anvil-dpo": "/m/dpo"})
    assert env["LORA_ADAPTERS"] == "anvil-sft=/m/sft,anvil-dpo=/m/dpo"


def test_tool_call_request_is_openai_shaped():
    req = serve.build_tool_call_request("Weather in Paris?", TOOLS)
    assert req["messages"][0]["content"] == "Weather in Paris?"
    assert req["tools"] == TOOLS
    assert req["temperature"] == 0.0
