"""Module 12 smoke tests — inference quantization (GGUF/AWQ/GPTQ).

Offline (no GPU, no external tooling): we verify the merge-then-quantize pipeline produces standalone
weights (the prerequisite for every format), and that the llama.cpp command construction is correct,
including rejecting an unknown GGUF quant type. The conversions themselves need llama.cpp / a GPU and
are out of scope for the offline suite.

Run from the repo root: ``uv run pytest module-12/tests/``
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

from anvil import quantize  # noqa: E402
from anvil.train_sft import train_sft  # noqa: E402


def test_prepare_merged_yields_standalone_weights(tmp_path):
    adapter = tmp_path / "adapter"
    train_sft(tier="tiny", use_lora=True, data_limit=4, output_dir=str(adapter),
              bf16=False, max_steps=1, per_device_train_batch_size=2, save_strategy="no")
    merged = quantize.prepare_merged(str(adapter), str(tmp_path / "merged"), base_tier="tiny")
    # standalone full weights (no adapter_config) — ready for any quantizer
    assert (pathlib.Path(merged) / "config.json").exists()
    assert not (pathlib.Path(merged) / "adapter_config.json").exists()


def test_gguf_commands_are_well_formed():
    conv = quantize.gguf_convert_command("merged/", "out/anvil-f16.gguf", llama_cpp_dir="llama.cpp")
    assert "convert_hf_to_gguf.py" in conv[1] and "--outtype" in conv and "f16" in conv
    q = quantize.gguf_quantize_command("out/anvil-f16.gguf", "out/anvil-q4.gguf", "q4_k_m")
    assert q[-1] == "q4_k_m" and "llama-quantize" in q[0]


def test_unknown_gguf_quant_rejected():
    with pytest.raises(ValueError, match="unknown GGUF quant"):
        quantize.gguf_quantize_command("a.gguf", "b.gguf", "q3_banana")


def test_quant_types_listed():
    assert "q4_k_m" in quantize.GGUF_QUANT_TYPES
