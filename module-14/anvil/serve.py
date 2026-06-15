"""Serve Anvil (Module 13): vLLM (adapter, hot-swappable), Ollama (merged GGUF), TGI (multi-LoRA).

Three ways to put Anvil behind an API, each with a different trade-off:
  * **vLLM** serves the LoRA adapter directly (``--enable-lora``) — no merge needed, you can host
    many adapters on one base. ⚠️ Loading adapters at *runtime*
    (``VLLM_ALLOW_RUNTIME_LORA_UPDATING=1``) is a security risk — never expose it in production.
  * **Ollama** runs the merged GGUF from Module 12 via a Modelfile — great for local / Apple Silicon.
  * **TGI** serves multiple LoRA adapters via the ``LORA_ADAPTERS`` env var.

All three speak the OpenAI chat-completions shape, so ``build_tool_call_request`` works against any of
them. The actual server calls / benchmarks are ``serve``-marked; payload and command construction are
verified offline.
"""
from __future__ import annotations


def vllm_serve_command(base_model: str, *, adapter_path: str | None = None,
                       max_lora_rank: int = 16, port: int = 8000) -> list[str]:
    """Build a ``vllm serve`` command. With ``adapter_path`` it serves the LoRA adapter under the name
    ``anvil`` (no merge); without it, it serves merged/base weights directly."""
    cmd = ["vllm", "serve", base_model, "--port", str(port)]
    if adapter_path:
        cmd += ["--enable-lora", "--lora-modules", f"anvil={adapter_path}",
                "--max-lora-rank", str(max_lora_rank)]
    return cmd


def ollama_modelfile(gguf_path: str, *, stop: str = "<|im_end|>") -> str:
    """Render an Ollama Modelfile that loads Anvil's merged GGUF (Module 12) and stops on the turn end."""
    return (
        f"FROM {gguf_path}\n"
        f'PARAMETER stop "{stop}"\n'
        "PARAMETER temperature 0\n"
    )


def tgi_env(adapter_paths: dict[str, str]) -> dict[str, str]:
    """The env for TGI multi-LoRA serving: ``LORA_ADAPTERS=name=path,name2=path2``."""
    return {"LORA_ADAPTERS": ",".join(f"{name}={path}" for name, path in adapter_paths.items())}


def build_tool_call_request(query: str, tools: list[dict], *, model: str = "anvil",
                            temperature: float = 0.0) -> dict:
    """An OpenAI-compatible chat-completions payload for a tool-call request (works on vLLM/Ollama/TGI)."""
    return {
        "model": model,
        "messages": [{"role": "user", "content": query}],
        "tools": tools,
        "temperature": temperature,
    }


def call_endpoint(base_url: str, request: dict, *, timeout: float = 30.0) -> dict:
    """POST a chat-completions request to a running server and return the JSON response (``serve``)."""
    import requests

    resp = requests.post(f"{base_url.rstrip('/')}/v1/chat/completions", json=request, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def benchmark_latency(base_url: str, request: dict, *, n: int = 20) -> dict:
    """Measure mean latency over ``n`` calls against a running endpoint (``serve``)."""
    import time

    lat = []
    for _ in range(n):
        t0 = time.perf_counter()
        call_endpoint(base_url, request)
        lat.append(time.perf_counter() - t0)
    lat.sort()
    return {"n": n, "mean_s": sum(lat) / n, "p50_s": lat[n // 2], "p95_s": lat[int(n * 0.95)]}
