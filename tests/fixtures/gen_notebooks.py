"""Generate one Colab/Kaggle notebook per module — the free-T4 path companion to each lab.md.

Each notebook: install the pinned stack, wire HF_TOKEN, clone the repo, prove the code with the
offline test suite, then run the module's real command (with a GPU-requirement note). Run:
    python tests/fixtures/gen_notebooks.py
"""
from __future__ import annotations
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]

TITLE = {
    1: "When (Not) to Fine-Tune", 2: "Data & Chat Templates", 3: "SFT from Scratch",
    4: "LoRA", 5: "QLoRA on a Free GPU", 6: "Unsloth & Axolotl", 7: "Task-Grounded Eval",
    8: "DPO", 9: "The DPO Family (ORPO/KTO/SimPO)", 10: "GRPO + Verifiable Rewards",
    11: "Model Merging", 12: "Quantization (GGUF/AWQ/GPTQ)", 13: "Serving (vLLM/Ollama/TGI)",
    14: "Publishing to the Hub", 15: "Capstone: Anvil End to End",
}

# Per-module: (extra pip installs for the GPU run, the "real run" code, a GPU note).
RUN = {
    1:  ("", "from anvil.baseline import load_base_model, run_baseline, summarize\n"
            "model, tok = load_base_model()            # Qwen3-4B-Base (fits a T4 for inference)\n"
            "print(summarize(run_baseline(model, tok)))  # watch it fail the tool-call format",
            "Inference of a 4B model fits a free T4."),
    2:  ("", "from anvil import data\nfrom transformers import AutoTokenizer\n"
            "print(data.describe_split('train'))\n"
            "tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-4B-Base')\n"
            "row = data.load_rows('train', limit=1)[0]\n"
            "print(data.format_example(data.row_to_messages(row), tok))  # the chat template, with tools",
            "Data formatting is CPU-only — no GPU needed."),
    3:  ("", "from anvil.train_sft import train_sft\n"
            "# Module 3 is full SFT. A full 4B run needs a big GPU; subsample with data_limit to keep\n"
            "# it small. (use_lora=True raises a clear error until Module 4 wires lora_config; QLoRA on\n"
            "# a free T4 arrives in Module 5 — those are how we make it fit a free GPU.)\n"
            "train_sft(tier='full', use_lora=False, data_limit=500)",
            "Full fine-tuning a 4B needs a large GPU; LoRA (M4) and QLoRA (M5) make it fit a free T4."),
    4:  ("bitsandbytes==0.49.2", "from anvil.train_sft import train_sft\n"
            "train_sft(tier='full', use_lora=True, data_limit=1000)  # train ~1% of the weights",
            "LoRA on a bf16 4B is tight on a T4; QLoRA (M5) is the comfortable free path."),
    5:  ("bitsandbytes==0.49.2", "from anvil.train_sft import train_sft\n"
            "train_sft(tier='qlora', use_lora=True)   # 4-bit NF4 base -> fits a free T4",
            "QLoRA of a 4B fits a free 16 GB T4 — the pivot of the course."),
    6:  ("unsloth==2026.6.7", "from anvil.train_sft import train_sft\n"
            "train_sft(tier='unsloth', use_lora=True)  # ~2x faster (optional accelerator)",
            "Unsloth needs CUDA; it brings its own trl/torch — install it in a fresh runtime."),
    7:  ("", "from anvil import eval as ev, config, data\n"
            "from transformers import AutoModelForCausalLM\n"
            "base, tok = config.get_model_and_tokenizer('full')\n"
            "tuned = AutoModelForCausalLM.from_pretrained('outputs/anvil-sft/merged')  # your merged SFT\n"
            "print(ev.compare_base_vs_finetuned(base, tuned, tok, data.load_rows('eval', limit=100)))",
            "Eval generates from both models — a T4 handles a 4B for batched generation."),
    8:  ("bitsandbytes==0.49.2", "from anvil.train_dpo import train_dpo\n"
            "train_dpo(tier='qlora', use_lora=True)   # preference tuning on the SFT base",
            "DPO via QLoRA fits a free T4 (it loads a reference model too — keep batches small)."),
    9:  ("bitsandbytes==0.49.2", "from anvil.train_dpo import train_preference\n"
            "train_preference('kto', tier='qlora', use_lora=True)  # try 'orpo' / 'simpo' too",
            "Same QLoRA footprint as DPO; ORPO/SimPO are reference-free (a bit lighter)."),
    10: ("bitsandbytes==0.49.2", "from anvil.train_grpo import train_grpo\n"
            "train_grpo(tier='qlora', use_lora=True)  # 💸 GRPO is heavy — a rented GPU may be needed",
            "GRPO rollouts are heavy; Unsloth claims ~80% less VRAM, but a rented A100 may be needed."),
    11: ("mergekit==0.1.4", "from anvil import merge\n"
            "merge.merge_adapter('outputs/anvil-dpo', 'outputs/anvil-merged', base_tier='qlora')\n"
            "merge.write_mergekit_config(['outputs/anvil-sft-merged', 'outputs/anvil-dpo-merged'],\n"
            "                            'merge.yml', method='slerp')",
            "merge_and_unload runs on CPU/GPU; mergekit needs RAM for full weights."),
    12: ("gptqmodel==7.1.0", "from anvil import quantize\n"
            "quantize.prepare_merged('outputs/anvil-dpo', 'outputs/anvil-merged', base_tier='qlora')\n"
            "# GGUF needs a llama.cpp checkout; GPTQ needs a GPU:\n"
            "# quantize.to_gptq('outputs/anvil-merged', 'outputs/anvil-gptq')",
            "GGUF conversion needs llama.cpp; AWQ/GPTQ need a GPU."),
    13: ("vllm==0.23.0", "from anvil import serve\n"
            "print(' '.join(serve.vllm_serve_command('Qwen/Qwen3-4B-Base', adapter_path='outputs/anvil-dpo')))\n"
            "print(serve.ollama_modelfile('./anvil-q4_k_m.gguf'))",
            "vLLM needs CUDA; Ollama/llama.cpp run the merged GGUF locally (CPU/Apple Silicon)."),
    14: ("", "from anvil import hub\n"
            "card = hub.build_model_card('dupuis1212/anvil-qwen3-4b-dpo', stage='dpo')\n"
            "print(card)\n"
            "# hub.push_model('outputs/anvil-merged', 'dupuis1212/anvil-qwen3-4b', card=card)  # needs HF_TOKEN",
            "Pushing needs your HF_TOKEN with write access."),
    15: ("bitsandbytes==0.49.2", "from anvil.pipeline import run_pipeline\n"
            "summary = run_pipeline(tier='qlora', stages=('sft', 'dpo'))\n"
            "print(summary['stages'], summary['model_dir'])\nprint(summary['eval'])",
            "The full pipeline (SFT+DPO via QLoRA) fits a free T4; add GRPO on a rented GPU."),
}

CORE = ("trl==1.6.0 transformers==5.12.0 peft==0.19.1 datasets==5.0.0 "
        "accelerate==1.14.0 'huggingface_hub>=1.0,<2'")


def md(text): return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}
def code(text): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                        "source": text.splitlines(keepends=True)}


def notebook(n: int) -> dict:
    extra, run_code, gpu_note = RUN[n]
    install = f"!pip install -q {CORE}" + (f" {extra}" if extra else "")
    nb = {
        "cells": [
            md(f"# Fine-Tuning in Production — Module {n:02d}: {TITLE[n]}\n\n"
               f"The free Colab/Kaggle **T4** path. Full step-by-step write-up: `module-{n:02d}/lab.md`.\n\n"
               f"> **GPU note:** {gpu_note}"),
            md("## 1. Install the pinned stack"),
            code(install),
            md("## 2. Wire your Hugging Face token"),
            code("import os, getpass\n"
                 "os.environ['HF_TOKEN'] = getpass.getpass('HF_TOKEN: ')  # never hard-code it"),
            md("## 3. Get the labs"),
            code("![ -d finetune-prod-labs] || git clone https://github.com/dupuis1212/finetune-prod-labs.git\n"
                 f"%cd finetune-prod-labs/module-{n:02d}"),
            md("## 4. Prove the code offline (no GPU needed)"),
            code(f"!python -m pytest tests/ -q"),
            md(f"## 5. Run Module {n:02d}"),
            code(run_code),
        ],
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }
    return nb


def main() -> None:
    for n in range(1, 16):
        path = ROOT / f"module-{n:02d}" / "notebook.ipynb"
        path.write_text(json.dumps(notebook(n), indent=1))
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
