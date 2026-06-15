"""Shared offline test support for finetune-prod-labs (Anvil).

A fine-tuning course can't fake the model the way an agent course fakes an LLM — the trainers need
real weights. So instead of a `FakeModel`, every offline smoke test runs the REAL trainers
(`SFTTrainer`/`DPOTrainer`/`GRPOTrainer`) for 1-2 steps on a TINY Qwen3 model shipped in the repo
(``tests/fixtures/tiny-qwen3``). That fixture carries Qwen3-4B-Base's exact tool-calling chat
template, so the data/eval/format logic is exercised against the SAME ``<tool_call>{...}</tool_call>``
shape Anvil learns in production — with NO GPU and NO network (``local_files_only=True``).

What the offline suite verifies: data formatting & chat-template application, the training scripts
run end to end (loss goes down on a tiny model), eval metrics parse/score correctly, merge/quantize/
serve/hub plumbing is wired right. What it does NOT verify: model *quality* (that needs a real GPU
run — the ``live``/``gpu`` tests) — exactly like the ``live`` tests in the other courses.

Markers (06-FIL-ROUGE-SPEC §2):
- ``live``  : real Hub download / real model — skipped unless ``ANVIL_LIVE_TESTS=1`` (+ ``HF_TOKEN``).
- ``gpu``   : needs CUDA (QLoRA 4-bit, vLLM, GGUF) — skipped unless a GPU is present or ``ANVIL_GPU_TESTS=1``.
- ``serve`` : needs a running server — skipped unless ``ANVIL_SERVE_TESTS=1``.

Run from the repo root, e.g. ``uv run pytest module-03/tests/``.
"""
from __future__ import annotations

import os
import pathlib
import sys

import pytest

# --- offline by default: the suite never touches the network unless a `live` test opts in ---
if os.environ.get("ANVIL_LIVE_TESTS") != "1":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1")  # ORPO/CPO/PPO live in trl.experimental

REPO_ROOT = pathlib.Path(__file__).resolve().parent
TINY_DIR = REPO_ROOT / "tests" / "fixtures" / "tiny-qwen3"


# ---------------------------------------------------------------------------
# Tiny offline model + tokenizer (the floor every trainer smoke test stands on)
# ---------------------------------------------------------------------------
def _ensure_tiny() -> str:
    """Return the tiny fixture path, building it once if it is missing (reproducible, no network)."""
    if not (TINY_DIR / "config.json").exists():
        import runpy
        runpy.run_path(str(REPO_ROOT / "tests" / "fixtures" / "build_tiny.py"), run_name="__main__")
    return str(TINY_DIR)


@pytest.fixture(scope="session")
def tiny_dir() -> str:
    return _ensure_tiny()


@pytest.fixture(scope="session")
def tiny_tokenizer(tiny_dir):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tiny_dir, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


@pytest.fixture
def tiny_model(tiny_dir):
    """Factory: a FRESH tiny model each call (training mutates weights, so don't share)."""
    from transformers import AutoModelForCausalLM

    def _make():
        return AutoModelForCausalLM.from_pretrained(tiny_dir, local_files_only=True)
    return _make


# ---------------------------------------------------------------------------
# Tiny in-memory tool-calling data (positives + a negative), in Anvil's schema
# ---------------------------------------------------------------------------
WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "City name"}},
            "required": ["city"],
        },
    },
}


@pytest.fixture
def sample_rows():
    """A handful of Anvil on-disk rows: positives (a tool call) + one negative (no call)."""
    cities = ["Paris", "Tokyo", "Lima", "Oslo", "Cairo", "Dakar"]
    rows = [
        {"query": f"What's the weather in {c}?", "tools": [WEATHER_TOOL],
         "tool_calls": [{"name": "get_weather", "arguments": {"city": c}}],
         "negative_reason": None, "source_model": "test/fixture"}
        for c in cities
    ]
    rows.append({"query": "Write me a poem about the sea.", "tools": [WEATHER_TOOL],
                 "tool_calls": None, "negative_reason": "unanswerable",
                 "source_model": "test/fixture"})
    return rows


# ---------------------------------------------------------------------------
# Marker policy
# ---------------------------------------------------------------------------
def _gpu_available() -> bool:
    if os.environ.get("ANVIL_GPU_TESTS") == "1":
        return True
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def pytest_collection_modifyitems(config, items):
    run_live = os.environ.get("ANVIL_LIVE_TESTS") == "1"
    run_gpu = _gpu_available()
    run_serve = os.environ.get("ANVIL_SERVE_TESTS") == "1"
    skip_live = pytest.mark.skip(reason="live: set ANVIL_LIVE_TESTS=1 and HF_TOKEN to run")
    skip_gpu = pytest.mark.skip(reason="gpu: no CUDA device (set ANVIL_GPU_TESTS=1 to force)")
    skip_serve = pytest.mark.skip(reason="serve: set ANVIL_SERVE_TESTS=1 with a running server")
    for item in items:
        if "live" in item.keywords and not run_live:
            item.add_marker(skip_live)
        if "gpu" in item.keywords and not run_gpu:
            item.add_marker(skip_gpu)
        if "serve" in item.keywords and not run_serve:
            item.add_marker(skip_serve)


# ---------------------------------------------------------------------------
# Per-module `anvil` package isolation in the cumulative suite
# ---------------------------------------------------------------------------
# Every module-NN/ ships its own self-contained top-level `anvil` package, all sharing that name.
# The cumulative run imports every smoke_test.py, so sys.modules['anvil'] would otherwise point at
# whichever module was imported LAST, and a runtime `import anvil.x` in a test would bind to the
# WRONG snapshot. Each smoke_test.py prepends its own MODULE_DIR and clears cached `anvil*` at import
# time; we snapshot those bindings at collection and restore them before each test runs.
_ANVIL_SNAPSHOTS: dict[str, dict[str, object]] = {}


def _module_dir_for(path) -> str | None:
    module_dir = pathlib.Path(str(path)).resolve().parent.parent  # tests/ -> module-NN/
    return str(module_dir) if (module_dir / "anvil").is_dir() else None


def _snapshot_anvil(module_dir: str) -> None:
    snap = {}
    for name, mod in list(sys.modules.items()):
        if name != "anvil" and not name.startswith("anvil."):
            continue
        mod_file = getattr(mod, "__file__", "") or ""
        if mod_file.startswith(module_dir + os.sep):
            snap[name] = mod
    if snap:
        _ANVIL_SNAPSHOTS[module_dir] = snap


@pytest.hookimpl(hookwrapper=True)
def pytest_pycollect_makemodule(module_path, parent):
    outcome = yield
    module_dir = _module_dir_for(module_path)
    if module_dir is None:
        return
    mod = outcome.get_result()
    if mod is not None:
        try:
            mod.obj  # force import of the test file (and its module-NN/anvil imports)
        except Exception:
            return
    _snapshot_anvil(module_dir)


@pytest.fixture(autouse=True)
def _bind_anvil_to_this_module(request):
    module_dir = _module_dir_for(request.fspath)
    if module_dir is not None and module_dir in _ANVIL_SNAPSHOTS:
        for name in [n for n in list(sys.modules) if n == "anvil" or n.startswith("anvil.")]:
            del sys.modules[name]
        sys.modules.update(_ANVIL_SNAPSHOTS[module_dir])
        if sys.path[:1] != [module_dir]:
            sys.path.insert(0, module_dir)
    yield
