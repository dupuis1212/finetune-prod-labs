"""Merging (Module 11): fold an adapter into the base, and combine model variants with mergekit.

Two different operations both called "merging":
  1. ``merge_adapter`` — fold a LoRA adapter back into the base weights (``merge_and_unload``). This
     is mandatory before GGUF/AWQ/GPTQ (Module 12) and gives zero-latency inference. ⚠️ A QLoRA
     adapter must be merged into a FULL-precision base, never the 4-bit one (you'd bake in
     quantization error).
  2. ``write_mergekit_config`` / ``run_mergekit`` — combine *separate* fine-tunes (e.g. Anvil-SFT and
     Anvil-DPO) into one model with no GPU and no gradients (mergekit, arXiv 2403.13257): SLERP for
     two models, TIES/DARE for three or more.
"""
from __future__ import annotations

import pathlib

from . import config


def merge_adapter(adapter_dir: str, output_dir: str, *, base_tier: str = "qlora"):
    """Fold a LoRA/QLoRA adapter into its base and save standalone weights. Returns (model, tokenizer)."""
    from peft import PeftModel

    # Merge into a FULL-precision base even if the adapter was trained with QLoRA (4-bit).
    load_tier = "full" if base_tier == "qlora" else base_tier
    base, tokenizer = config.get_model_and_tokenizer(load_tier)
    merged = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()
    pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    return merged, tokenizer


def write_mergekit_config(model_paths: list[str], output_path: str, *, method: str = "slerp",
                          base_model: str | None = None) -> dict:
    """Write a mergekit YAML config and return the config dict.

    * ``slerp`` — spherical interpolation of exactly TWO models (smooth blend).
    * ``ties`` / ``dare_ties`` — combine THREE or more by electing parameter signs and dropping
      redundant deltas (handles interference better than naive averaging).
    """
    import yaml

    if method == "slerp":
        if len(model_paths) != 2:
            raise ValueError("slerp merges exactly two models")
        cfg = {
            "merge_method": "slerp",
            "base_model": model_paths[0],
            "slices": [{"sources": [{"model": m, "layer_range": [0, 36]} for m in model_paths]}],
            "parameters": {"t": 0.5},
            "dtype": "bfloat16",
        }
    elif method in ("ties", "dare_ties"):
        base = base_model or model_paths[0]
        cfg = {
            "merge_method": method,
            "base_model": base,
            "models": [{"model": m, "parameters": {"weight": 1.0 / len(model_paths), "density": 0.5}}
                       for m in model_paths],
            "dtype": "bfloat16",
        }
    else:
        raise ValueError(f"unknown merge method {method!r} (use slerp/ties/dare_ties)")

    pathlib.Path(output_path).write_text(yaml.safe_dump(cfg, sort_keys=False))
    return cfg


def run_mergekit(config_path: str, output_dir: str, *, cuda: bool = True) -> str:
    """Run mergekit on a config (needs ``pip install 'mergekit==0.1.4'``). Returns out dir.

    Set ``cuda=False`` on a CPU-only box (slower, but mergekit needs no GPU — that is the whole point
    of merging). No source edit required."""
    import subprocess

    cmd = ["mergekit-yaml", config_path, output_dir] + (["--cuda"] if cuda else [])
    subprocess.run(cmd, check=True)
    return output_dir
