# Module 13 — Serve It: vLLM, Ollama, and TGI

This module turns Anvil from a training artifact into an **endpoint**. `anvil/serve.py` serves Anvil two complementary ways — **vLLM** with `--enable-lora` over the Module-4/5 LoRA **adapter** (no merge; multi-LoRA-ready), and **Ollama** over the Module-12 **merged GGUF** (CPU / Apple Silicon, no GPU) — plus a `LORA_ADAPTERS` env builder for **TGI** multi-LoRA at scale (surveyed, not deployed). One OpenAI-shaped tool-call request works against any of them; you call each, confirm the tool-call JSON is valid, and measure latency (mean / p50 / p95). Serving foundations only — scaling (continuous batching, KV-cache, autoscaling) is the future *Turbine* course.

## Key commands

```python
from anvil import serve

# vLLM: serve the LoRA adapter directly (no merge)
serve.vllm_serve_command("Qwen/Qwen3-4B-Base", adapter_path="outputs/anvil-dpo")
# -> vllm serve Qwen/Qwen3-4B-Base --port 8000 --enable-lora
#      --lora-modules anvil=outputs/anvil-dpo --max-lora-rank 16

# Ollama: serve the merged GGUF from Module 12
serve.ollama_modelfile("./anvil-q4_k_m.gguf")
# -> FROM ./anvil-q4_k_m.gguf\nPARAMETER stop "<|im_end|>"\nPARAMETER temperature 0

# TGI: the multi-LoRA env (deploy the base once, serve many adapters)
serve.tgi_env({"anvil-sft": "/m/sft", "anvil-dpo": "/m/dpo"})
# -> {"LORA_ADAPTERS": "anvil-sft=/m/sft,anvil-dpo=/m/dpo"}

# call + benchmark a running endpoint (notebook only: needs a live server)
req = serve.build_tool_call_request("What's the weather in Paris?", TOOLS)
serve.call_endpoint("http://localhost:8000", req)
serve.benchmark_latency("http://localhost:8000", req, n=20)
```

Step-by-step write-up (with the cost line): [`lab.md`](lab.md). Free Colab/Kaggle T4 path: [`notebook.ipynb`](notebook.ipynb).

## Install

The repo uses one shared root virtualenv: a single root `pyproject.toml` + committed `uv.lock` drive every module's offline smoke test on the locked core stack (Python 3.12, CPU, the tiny fixture). **GPU / serving / eval tooling is installed per runtime**, not locked in the root, because each manages its own conflicting torch/trl pins (see the comments in the root `pyproject.toml`). For this module's real serving:

```bash
# serving — on your GPU box / Colab (CUDA only); the offline tests need NONE of this:
uv pip install vllm==0.23.0          # vLLM (adapter serving)
# Ollama: install the local binary from https://ollama.com (CPU / Apple Silicon, no pip pin)
```

*(Pins verified June 2026; the stack churns weekly — re-check before a run.)*

## Run the offline tests

The smoke test **mocks the server** — no GPU, no network, no running vLLM/Ollama. It verifies command/Modelfile/env construction and the OpenAI-shaped tool-call payload. The real server calls (`call_endpoint`) and the latency benchmark (`benchmark_latency`) need a running server, so they're exercised only in the notebook — the offline suite never hits a live endpoint.

```bash
# from the repo root:
uv run pytest module-13/tests/
# 4 passed
```
