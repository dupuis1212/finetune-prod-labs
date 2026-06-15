# Lab 12 — Shrink Anvil for serving: GGUF + GPTQ

**Goal:** turn a trained Anvil (LoRA adapter / merged model) into servable artifacts — fold the adapter with `merge_and_unload` → `save_pretrained`, export a **GGUF** (`q4_k_m`, llama.cpp) and a **GPTQ** variant (via GPTQModel), then re-run the Module-7 eval to prove the quantized model still answers correctly.

**You'll see:** a standalone full-precision merged model on disk; a `.gguf` file well under the bf16 merge; the GPTQ calibration time; and a small **merged-vs-quantized** table where `valid_json` / `fn_acc` / `arg_match` barely move — a *measured* drop, not an assumed one.

**Observable result:** `quantize.py` and `merge.py` are library modules (no CLI) — drive them from the notebook or a one-liner, exactly as `notebook.ipynb` does:

```bash
# Step 0 (CPU): fold the adapter into a standalone bf16 model
uv run python -c "from anvil import quantize; quantize.prepare_merged('outputs/anvil-dpo', 'outputs/anvil-merged', base_tier='qlora')"
# GGUF (CPU is fine — needs a llama.cpp checkout):
uv run python -c "from anvil import quantize; quantize.to_gguf('outputs/anvil-merged', 'outputs/anvil-gguf')"
# GPTQ (CUDA only): quantize.to_gptq('outputs/anvil-merged', 'outputs/anvil-gptq')
```

```text
merged Anvil (bf16) saved to outputs/anvil-merged  (~8.0 GB)
GGUF: outputs/anvil-gguf/anvil-q4_k_m.gguf         (~2.4 GB)   # ← much smaller
GPTQ (CUDA): calibration 6 min 12 s → outputs/anvil-gptq
re-eval (merged vs GPTQ):
  valid_json:  0.94 -> 0.93   (-0.01)
  fn_acc:      0.91 -> 0.90   (-0.01)
  arg_match:   0.88 -> 0.86   (-0.02)
```

(Numbers are illustrative — measure your own. The size should drop sharply and the eval should barely move; a *large* drop means bump the level or switch format.)

---

## Step 1 — Setup

Start from the cumulative Module 12 state. The repo uses **one shared root venv + `pyproject.toml` + `uv.lock`** (Python 3.12); the locked core (`trl==1.6.0`, `transformers==5.12.0`, `peft==0.19.1`, `datasets==5.0.0`, `accelerate==1.14.0`) is all the **offline** path needs:

```bash
uv venv --python 3.12
uv sync                                   # installs the locked core
cp module-12/.env.example module-12/.env  # put your HF_TOKEN in it (never commit .env)
```

For the quantization itself, layer the inference tooling per the `pyproject.toml` comments — these manage their own torch/trl pins, so they're installed per runtime, not locked:

```bash
# GGUF — needs a llama.cpp checkout (convert_hf_to_gguf.py + llama-quantize); builds on CPU
git clone https://github.com/ggml-org/llama.cpp && (cd llama.cpp && cmake -B build && cmake --build build)
# GPTQ — GPTQModel (ModelCloud, NOT auto-gptq); CUDA only
pip install gptqmodel==7.1.0
```

Re-check the GPTQModel / llama.cpp versions on the day you run — the stack churns weekly (*as of June 2026*). Confirm the GPU for the GPTQ variant: `python -c "import torch; print(torch.cuda.get_device_name())"`.

## Step 2 — Merge the adapter (reuses Module 11)

Every quantization path starts by folding the adapter into a standalone, full-precision model. `quantize.prepare_merged` calls `merge.merge_adapter`, which reloads `MODEL_ID` in **bf16** (never the 4-bit base, even for a QLoRA adapter — merging into 4-bit bakes in quantization error), applies `PeftModel.from_pretrained(...).merge_and_unload()`, and `save_pretrained`s a complete HF directory:

```python
def prepare_merged(adapter_dir, merged_dir, *, base_tier="qlora"):
    """Step 0 of every quantization path: fold the adapter into full weights (Module 11)."""
    merge.merge_adapter(adapter_dir, merged_dir, base_tier=base_tier)
    return merged_dir
```

`merge_and_unload` is the contract introduced in Module 11 — reuse it, don't reinvent it. The output directory (`config.json` + safetensors + tokenizer) is the input to every quantizer.

## Step 3 — Export GGUF (`q4_k_m`, via llama.cpp)

`quantize.to_gguf` builds and runs two llama.cpp commands: `convert_hf_to_gguf.py` writes a 16-bit GGUF, then `llama-quantize` k-quantizes it to `q4_k_m`. The level is validated against `GGUF_QUANT_TYPES` (an unknown level raises rather than producing garbage):

```python
GGUF_QUANT_TYPES = ("f16", "q8_0", "q5_k_m", "q4_k_m", "q4_0")

def to_gguf(merged_dir, out_dir, *, quant_type="q4_k_m", llama_cpp_dir="llama.cpp"):
    out = pathlib.Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    f16 = str(out / "anvil-f16.gguf")
    quant = str(out / f"anvil-{quant_type}.gguf")
    subprocess.run(gguf_convert_command(merged_dir, f16, llama_cpp_dir=llama_cpp_dir), check=True)
    subprocess.run(gguf_quantize_command(f16, quant, quant_type, llama_cpp_dir=llama_cpp_dir), check=True)
    return quant
```

GGUF k-quants need **no calibration** — this step is just the conversion. Print the `.gguf` size and compare it to the bf16 merge.

## Step 4 — Export GPTQ (the GPU variant, via GPTQModel)

`quantize.to_gptq` is the one place the GPU quantizer lives. `GPTQModel.load(...)` takes a `QuantizeConfig(bits=4, group_size=128)`, `.quantize(calibration)` runs the layer-wise Hessian pass over a small calibration set, and `.save` writes the quantized directory. **No `auto_gptq` import** — AutoGPTQ is archived:

```python
def to_gptq(merged_dir, out_dir, *, bits=4, group_size=128, calibration=None):
    """Quantize to GPTQ with GPTQModel (NOT AutoGPTQ — archived). Needs [quant] + a GPU."""
    from gptqmodel import GPTQModel, QuantizeConfig
    samples = calibration or ["Hello, what's the weather in Paris?"] * 16
    model = GPTQModel.load(merged_dir, QuantizeConfig(bits=bits, group_size=group_size))
    model.quantize(samples)
    model.save(out_dir)
    return out_dir
```

For the real run, build the calibration set from a few hundred formatted tool-call prompts via `anvil.data` (Module 2) and pass it as `calibration=`. **Time the `.quantize` call** and report it — that's the calibration cost (~minutes on a 4B/T4; ~10–20 min on an 8B/A100, *as of June 2026* — measure your own).

## Step 5 — Re-evaluate (Module 7, unchanged) and read the drop

Reload the GPTQ model in Transformers and run the **frozen** `eval.evaluate` on the held-out split, against the bf16 merged model as the reference. This is **merged-vs-quantized** (isolating the quantization cost), not base-vs-fine-tuned:

```python
from anvil import eval as ev
before = ev.evaluate(merged_model, tokenizer, rows)    # bf16 reference
after  = ev.evaluate(gptq_model,   tokenizer, rows)     # GPTQ
print({k: (before[k], after[k]) for k in ("valid_json", "fn_acc", "arg_match")})
# GPTQ 4-bit: -0.8 pt fn_acc — acceptable
```

If the drop is large: bump the GGUF level (`q5_k_m`), prefer AWQ over a poorly-calibrated GPTQ, or widen the calibration set. The GGUF re-eval goes through `llama-cpp-python` if installed; otherwise defer it to Module 13 (where the GGUF gets loaded into Ollama anyway) and note it.

## Step 6 — Cost/time

Record the wall-clock — GGUF conversion (CPU, near-instant) + GPTQ calibration (the dominant cost) + re-eval — and write it into the cost line at the bottom of this file.

## Step 7 — Test it (offline, no GPU, no llama.cpp, no network)

The smoke test verifies the **pipeline** without any heavy tooling: it runs a 1-step tiny SFT to produce an adapter, asserts `prepare_merged` yields standalone full weights (`config.json` present, **no** `adapter_config.json`), and checks the llama.cpp command construction — including that an unknown quant type is rejected:

```python
def test_prepare_merged_yields_standalone_weights(tmp_path):
    adapter = tmp_path / "adapter"
    train_sft(tier="tiny", use_lora=True, data_limit=4, output_dir=str(adapter),
              bf16=False, max_steps=1, per_device_train_batch_size=2, save_strategy="no")
    merged = quantize.prepare_merged(str(adapter), str(tmp_path / "merged"), base_tier="tiny")
    assert (pathlib.Path(merged) / "config.json").exists()
    assert not (pathlib.Path(merged) / "adapter_config.json").exists()
```

Run it from the repo root:

```bash
uv run pytest module-12/tests/
# 4 passed
```

It needs none of the GPU/llama.cpp extras — it runs on the locked core alone, deterministically, with `local_files_only=True`. The real conversions are exercised only on a GPU box (`to_gptq`) or with a llama.cpp checkout (`to_gguf`); the offline suite stays green in CI without a GPU (decision F14).

## Try it yourself (not graded)

1. Export a *more* aggressive GGUF (`q5_k_m`) and a *less* aggressive one (`q8_0`), re-evaluate all three levels, and plot the size/quality trade-off — the "how few bits can I afford" curve.
2. Build the GPTQ variant **and** an AWQ variant on the same merged model; compare calibration time and eval drop, and check the "AWQ ≈ best trade-off" claim on Anvil yourself.

## What this lab does NOT do

- **No serving** (M13) — no Ollama, no vLLM, no TGI, no latency/throughput benchmark. We *produce* the GGUF and GPTQ; that's all.
- **No `push_to_hub` / model card** (M14) — the artifacts stay local; the `anvil-qwen3-4b-gguf` repo arrives in M14.
- **No `AutoGPTQ`** — GPTQ is **GPTQModel** (ModelCloud), full stop.
- **No quantizing a bare adapter** — always `merge_and_unload` first, into the **bf16** base.
- **No re-training** (QLoRA/DPO/GRPO are done — M5/M8/M10); **no QAT** (named once to frame PTQ, never implemented).

> Estimated cost: ~\$0.00 / a few min on a free Colab/Kaggle T4 — GGUF builds on CPU, and a 4B GPTQ calibration fits a free T4 (June 2026 prices; see Module 1's GPU cost notes). If you calibrate a larger model on a rented A100, it's ~\$0.20–\$1 / ~10–20 min.

Verified against **trl 1.6.0, transformers 5.12.0, peft 0.19.1, gptqmodel 7.1.0** (June 2026).
