# Module 13 lab — Serve Anvil: vLLM, Ollama, and TGI

**Objective:** serve Anvil two ways — vLLM `--enable-lora` over the LoRA adapter (M4/M5) and Ollama over the merged GGUF (M12) — call each with the same tool-call prompt, confirm the tool-call JSON is valid, and measure latency.

**Observable result:** the rendered `vllm serve` command and Ollama Modelfile, a validated tool-call JSON from each endpoint, and a latency report for both:

```bash
uv run pytest module-13/tests/
# 4 passed
```

```text
# in the Colab/Kaggle T4 notebook, after serving:
vllm serve Qwen/Qwen3-4B-Base --port 8000 --enable-lora --lora-modules anvil=outputs/anvil-dpo --max-lora-rank 16
FROM ./anvil-q4_k_m.gguf
PARAMETER stop "<|im_end|>"
PARAMETER temperature 0

vLLM  (GPU/T4): {'n': 20, 'mean_s': ~0.2, 'p50_s': ~0.2, 'p95_s': ~0.3}
Ollama (CPU)  : {'n': 20, 'mean_s': ~2.x, 'p50_s': ~2.x, 'p95_s': ~3.x}   # slower, but $0 / no GPU
# numbers are illustrative — print your own "on my run, June 2026"
```

This lab serves what you already built. Nothing is re-trained, re-merged, or re-quantized: you reuse the **adapter** from Modules 4/5/8–10 (e.g. `outputs/anvil-dpo`) and the **merged GGUF** from Module 12 (`./anvil-q4_k_m.gguf`).

## Steps

All `anvil/serve.py` helpers are used below. The offline smoke test (`tests/smoke_test.py`) mocks the server, so command/Modelfile/env construction and the OpenAI-shaped payload are verified with **no GPU, no network, no running server**.

**1. Set up.** Open `module-13/notebook.ipynb` on Colab/Kaggle with a **T4** runtime (for vLLM). Install the pinned stack (vLLM is CUDA-only):

```bash
uv pip install trl==1.6.0 transformers==5.12.0 peft==0.19.1 datasets==5.0.0 \
  accelerate==1.14.0 'huggingface_hub>=1.0,<2' vllm==0.23.0
```

Install **Ollama** (the local binary, latest stable — note the version you test) for the CPU path. Set `HF_TOKEN` in your environment if you pull the base from the Hub. Bring forward the inherited artifacts: the adapter directory (`outputs/anvil-dpo`) and the merged GGUF (`./anvil-q4_k_m.gguf`).

**2. Serve the adapter via vLLM.** Build the command with `serve.vllm_serve_command` and launch it:

```python
from anvil import serve
cmd = serve.vllm_serve_command("Qwen/Qwen3-4B-Base", adapter_path="outputs/anvil-dpo")
print(" ".join(cmd))
# vllm serve Qwen/Qwen3-4B-Base --port 8000 --enable-lora
#   --lora-modules anvil=outputs/anvil-dpo --max-lora-rank 16
```

`--enable-lora` turns on adapter support, `--lora-modules anvil=<path>` registers the adapter under the name `anvil`, and `--max-lora-rank 16` must be ≥ Anvil's LoRA rank (`r=16`, M4). Run the command in a shell, then poll `GET /v1/models` until `anvil` appears. *(Re-check the vLLM flags against the docs at your pinned version — vLLM 0.23.0, June 2026.)*

**3. Serve the merged GGUF via Ollama.** Render the Modelfile with `serve.ollama_modelfile`, write it to `Modelfile`, and register it:

```python
print(serve.ollama_modelfile("./anvil-q4_k_m.gguf"))
# FROM ./anvil-q4_k_m.gguf
# PARAMETER stop "<|im_end|>"     # Qwen3 closes turns here
# PARAMETER temperature 0
```

```bash
ollama create anvil -f Modelfile   # Ollama now serves on :11434
```

**4. Call both endpoints with the same prompt.** Build one OpenAI-shaped tool-call request with `serve.build_tool_call_request` and POST it to each with `serve.call_endpoint`:

```python
TOOLS = [{"type": "function", "function": {"name": "get_weather",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
req = serve.build_tool_call_request("What's the weather in Paris?", TOOLS)

vllm_resp = serve.call_endpoint("http://localhost:8000", req)      # GPU, adapter
ollama_resp = serve.call_endpoint("http://localhost:11434", req)   # CPU, merged GGUF
```

Confirm each response is a valid tool call with the right name using the Module-7 parser (`from anvil import eval; eval.parse_tool_calls(...)`) — a serving smoke check, not the formal eval.

**5. Measure latency.** Run `serve.benchmark_latency` against each endpoint (mean / p50 / p95 over `n` calls) and compare in prose — GPU vs CPU are two regimes, not a race:

```python
print(serve.benchmark_latency("http://localhost:8000", req, n=20))   # vLLM / T4
print(serve.benchmark_latency("http://localhost:11434", req, n=20))  # Ollama / CPU
```

**6. Record cost/time.** Note the wall-clock and fill in the cost line below.

**7. Run the offline tests.** `tests/smoke_test.py` mocks the server: it asserts `vllm_serve_command` adds `--enable-lora` and `anvil=<path>` only when given an adapter, that `ollama_modelfile` starts with `FROM` and stops on `<|im_end|>`, that `tgi_env` builds `LORA_ADAPTERS=name=path,...`, and that the tool-call payload is OpenAI-shaped. The real server calls (`call_endpoint`, `benchmark_latency`) need a running server, so they're exercised only in the notebook — the offline suite never hits a live endpoint.

```bash
uv run pytest module-13/tests/
# 4 passed
```

## Try it yourself

1. **Two adapters on one base.** Launch vLLM with `--lora-modules anvil=outputs/anvil-dpo other=outputs/anvil-sft` and route by request (`build_tool_call_request(..., model="anvil")` vs `model="other"`). One base in VRAM, two specialists — that's multi-LoRA.
2. **Measure TTFT.** Extend `benchmark_latency` to stream the response and stop the clock at the first content chunk; compare TTFT vs total latency on vLLM (GPU) and Ollama (CPU) for the same prompt, and quantify the "GPU throughput vs zero-infra CPU" trade-off.

## What this lab does NOT do

- No re-quantization or re-merge (M12 — reuse the existing GGUF and adapter).
- No exposing `VLLM_ALLOW_RUNTIME_LORA_UPDATING` / `/v1/load_lora_adapter` — explained as a security risk, never enabled on an exposed endpoint.
- No full TGI deployment — multi-LoRA is surveyed and `tgi_env` builds the `LORA_ADAPTERS` string, but TGI is not deployed (that's the Turbine course).
- No scaling / continuous batching / KV-cache tuning / autoscaling — single-request latency only, not throughput under load.
- No `push_to_hub` / model card (M14) — Anvil is served **locally**.

> Estimated cost: ~$0.00 / a few min on a free Colab/Kaggle T4 (vLLM) + local CPU (Ollama) at June 2026 prices.
