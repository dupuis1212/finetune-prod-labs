# Module 12 — Shrink It for Serving: GGUF, AWQ, GPTQ

This module adds `anvil/quantize.py` and extends `anvil/merge.py`: Anvil becomes a **servable artifact**.
A trained model is not a deployment format — a QLoRA run leaves a 4-bit base in memory plus a separate
adapter; a merge leaves fat bf16 weights. Neither loads in Ollama or serves fast on a modest GPU. So you
do two things: **fold the adapter into a full-precision base** with `merge_and_unload` (Module 11, on the
**bf16** base — never the 4-bit one), then **quantize for inference** (PTQ). The lab exports a **GGUF**
(`q4_k_m`, via llama.cpp's `convert_hf_to_gguf.py` + `llama-quantize`, for CPU/Apple Silicon/Ollama) and a
**GPTQ** variant (via **GPTQModel** — *not* the archived AutoGPTQ — for NVIDIA/vLLM), then re-runs the
Module-7 eval merged-vs-quantized to prove the quantized model still answers correctly. This is
*inference* quantization (PTQ), distinct from Module 5's *training-time* QLoRA. Serving these artifacts is
Module 13 (fence).

## Key commands

Install: the repo uses **one shared root venv + `pyproject.toml` + `uv.lock`** (Python 3.12). The locked
core (`trl==1.6.0`, `transformers==5.12.0`, `peft==0.19.1`, `datasets==5.0.0`, `accelerate==1.14.0`) is all
the offline path needs. GPU/serve/quant tooling is installed **per runtime** (it manages its own torch/trl
pins — see the `pyproject.toml` comments), not co-locked:

```bash
uv venv --python 3.12
uv sync                                   # locked core (offline path)
cp module-12/.env.example module-12/.env  # add your HF_TOKEN (never commit .env)

# Quantization tooling, per pyproject comments:
git clone https://github.com/ggml-org/llama.cpp   # GGUF: convert_hf_to_gguf.py + llama-quantize (CPU OK)
pip install gptqmodel==7.1.0                       # GPTQ: GPTQModel (ModelCloud, NOT auto-gptq); CUDA only
```

Merge the adapter, then quantize. `merge.py` and `quantize.py` are **library modules** (no CLI) —
call them from the notebook or a one-liner, the way `notebook.ipynb` does:

```bash
# Step 0: merge_and_unload -> save_pretrained (full-precision, bf16)
uv run python -c "from anvil import quantize; quantize.prepare_merged('outputs/anvil-dpo', 'outputs/anvil-merged', base_tier='qlora')"
# GGUF (q4_k_m; needs a llama.cpp checkout, CPU OK):
uv run python -c "from anvil import quantize; quantize.to_gguf('outputs/anvil-merged', 'outputs/anvil-gguf')"
# GPTQ (CUDA only): quantize.to_gptq('outputs/anvil-merged', 'outputs/anvil-gptq')
```

## Run the offline tests

The smoke test runs a 1-step tiny SFT, asserts `prepare_merged` yields **standalone** full weights
(no `adapter_config.json`), and checks the llama.cpp command construction (including rejecting an unknown
quant type) — **no GPU, no llama.cpp, no network**, deterministic:

```bash
uv run pytest module-12/tests/
# 4 passed
```

It needs none of the GPU/llama.cpp extras — it runs on the locked core alone (decision F14 — CI stays green
without a GPU). The real conversions (`to_gguf` needs llama.cpp; `to_gptq` needs CUDA) are out of scope for
the offline suite.

See `lab.md` for the step-by-step and the cost line. Verified against **trl 1.6.0, gptqmodel 7.1.0**
(June 2026).
