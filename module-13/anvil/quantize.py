"""Inference quantization (Module 12): shrink Anvil for serving — GGUF, AWQ, GPTQ.

The distinction to hold onto: Module 5's QLoRA is *training-time* quantization (bitsandbytes, on the
fly, no calibration). This module is *inference* / post-training quantization (PTQ) — a deployment
format. You always **merge the adapter first** (Module 11), then quantize the standalone weights:

    GGUF  — llama.cpp / Ollama, CPU & Apple Silicon, k-quants like q4_k_m
    AWQ   — activation-aware, the usual best speed/quality trade-off on GPU
    GPTQ  — high-throughput on NVIDIA, via GPTQModel (NOT the archived AutoGPTQ)

The actual conversions need external tooling (llama.cpp) or a GPU (gptqmodel/awq), so those calls are
gated. The merge-then-quantize *pipeline* and the command construction are verified offline.
"""
from __future__ import annotations

import pathlib

from . import merge

GGUF_QUANT_TYPES = ("f16", "q8_0", "q5_k_m", "q4_k_m", "q4_0")  # common llama.cpp targets


def prepare_merged(adapter_dir: str, merged_dir: str, *, base_tier: str = "qlora") -> str:
    """Step 0 of every quantization path: fold the adapter into full weights (Module 11)."""
    merge.merge_adapter(adapter_dir, merged_dir, base_tier=base_tier)
    return merged_dir


def gguf_convert_command(merged_dir: str, out_file: str, *, llama_cpp_dir: str = "llama.cpp") -> list[str]:
    """The llama.cpp command to convert HF weights to a 16-bit GGUF (the pre-quantization step)."""
    return ["python", str(pathlib.Path(llama_cpp_dir) / "convert_hf_to_gguf.py"),
            merged_dir, "--outfile", out_file, "--outtype", "f16"]


def gguf_quantize_command(f16_gguf: str, out_file: str, quant_type: str = "q4_k_m",
                          *, llama_cpp_dir: str = "llama.cpp") -> list[str]:
    """The llama.cpp command to k-quantize a 16-bit GGUF down to e.g. q4_k_m."""
    if quant_type not in GGUF_QUANT_TYPES:
        raise ValueError(f"unknown GGUF quant {quant_type!r}; pick from {GGUF_QUANT_TYPES}")
    return [str(pathlib.Path(llama_cpp_dir) / "llama-quantize"), f16_gguf, out_file, quant_type]


def to_gguf(merged_dir: str, out_dir: str, *, quant_type: str = "q4_k_m",
            llama_cpp_dir: str = "llama.cpp") -> str:
    """Convert then k-quantize to GGUF (needs a llama.cpp checkout). Returns the quantized path."""
    import subprocess

    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    f16 = str(out / "anvil-f16.gguf")
    quant = str(out / f"anvil-{quant_type}.gguf")
    subprocess.run(gguf_convert_command(merged_dir, f16, llama_cpp_dir=llama_cpp_dir), check=True)
    subprocess.run(gguf_quantize_command(f16, quant, quant_type, llama_cpp_dir=llama_cpp_dir),
                   check=True)
    return quant


def to_gptq(merged_dir: str, out_dir: str, *, bits: int = 4, group_size: int = 128,
            calibration: list[str] | None = None) -> str:
    """Quantize to GPTQ with GPTQModel (NOT AutoGPTQ — archived). Needs ``[quant]`` + a GPU."""
    from gptqmodel import GPTQModel, QuantizeConfig

    samples = calibration or ["Hello, what's the weather in Paris?"] * 16
    model = GPTQModel.load(merged_dir, QuantizeConfig(bits=bits, group_size=group_size))
    model.quantize(samples)
    model.save(out_dir)
    return out_dir
