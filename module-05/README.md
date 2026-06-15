# Module 5 — Make It Fit a Free GPU: QLoRA

This module makes Anvil's fine-tune fit a **free 16 GB Colab/Kaggle T4**. `config.py` gains `tier="qlora"`: `Qwen3-4B-Base` is loaded in **4-bit NF4** via `BitsAndBytesConfig` (the `qlora_bnb_config()` helper — `load_in_4bit` + `nf4` + double quantization + bf16 compute), prepared with `prepare_model_for_kbit_training`, then the Module-4 LoRA adapters go on top. The Module-3 `train_sft.py` is reused unchanged — only the *model loading* changes. You measure the peak VRAM, trigger and fix an OOM, and `lab.md` records the real time/cost. This is the course's "free to learn" pivot module.

## Key commands

The QLoRA path needs a CUDA GPU (bitsandbytes 4-bit kernels are CUDA-only). On a Colab/Kaggle T4 runtime:

```bash
# Core training stack is locked in the shared root pyproject.toml / uv.lock.
# GPU/eval/serve tooling is installed PER RUNTIME (see the pyproject comments). For this module:
pip install bitsandbytes==0.49.2          # CUDA only — the QLoRA 4-bit kernels

# Train Anvil with QLoRA (4-bit base + LoRA), on a T4:
uv run --env-file .env python -c \
  "from anvil.train_sft import train_sft; train_sft(tier='qlora', use_lora=True, \
   gradient_checkpointing=True, per_device_train_batch_size=1, gradient_accumulation_steps=8)"
```

See `lab.md` for the full step-by-step (VRAM measurement, the OOM demo and fix order, and the cost line).

## Run the offline tests

From the repo root — no GPU, no network, deterministic:

```bash
uv run pytest module-05/tests/
```

The offline suite asserts `qlora_bnb_config()` is built correctly (NF4 + double quant + bf16 compute) and re-confirms LoRA still trains end-to-end on the tiny fixture. The real 4-bit load is a `@pytest.mark.gpu` test, skipped without CUDA (force it on a GPU box with `ANVIL_GPU_TESTS=1`).
