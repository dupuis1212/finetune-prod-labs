# Module 5 lab — Make It Fit a Free GPU: QLoRA

**Objective:** make Anvil's SFT fit a free 16 GB Colab/Kaggle T4 by switching `config.py` to `tier="qlora"` (Qwen3-4B-Base in 4-bit NF4 + LoRA), measure the peak VRAM, trigger and fix an OOM, and record the real time/cost.

**Observable result:** `train_sft(tier="qlora", use_lora=True)` runs to completion on a T4, the loss goes down, and the final line prints the measured peak VRAM under 16 GB — where `train_sft(tier="full", use_lora=True)` (the Module-4 LoRA path on a full bf16 base) had been OOMing or grazing the ceiling.

```text
{'loss': 1.83, 'grad_norm': 0.71, 'learning_rate': 0.00019, 'epoch': 0.4}
...
{'loss': 0.42, 'train_runtime': 2014.7, ...}
peak VRAM: 9.41 GB        # comfortably under the 16 GB T4 budget
Anvil v0 (SFT) saved.
```

---

## Steps

> The real QLoRA path needs a CUDA GPU (bitsandbytes 4-bit kernels are CUDA-only). Use a free Colab/Kaggle T4 runtime, or any local NVIDIA GPU with ≥ 16 GB. The offline smoke test (Step 6) needs no GPU.

### 1. Set up the T4 runtime

On Colab or Kaggle, pick a **T4 GPU** runtime. The repo locks the core training stack in the shared root `pyproject.toml` (torch, transformers, trl, peft, datasets, accelerate via `uv.lock`); the CUDA-only piece for QLoRA is installed per-runtime:

```bash
pip install bitsandbytes==0.49.2   # CUDA only — the QLoRA 4-bit kernels
```

Put `HF_TOKEN` in the environment (a `.env` file or a Colab secret — never hard-coded; see `.env.example`), then confirm the GPU:

```python
import torch
print(torch.cuda.get_device_name())   # -> "Tesla T4"
```

### 2. The `tier="qlora"` branch (frozen in `config.py`)

The change is already wired in `anvil/config.py` and frozen here. `qlora_bnb_config()` builds the canonical 4-bit NF4 config (`load_in_4bit=True`, `bnb_4bit_quant_type="nf4"`, `bnb_4bit_use_double_quant=True`, `bnb_4bit_compute_dtype=torch.bfloat16`), and `get_model_and_tokenizer("qlora")` loads `MODEL_ID` with it and calls `prepare_model_for_kbit_training` before the LoRA adapters go on. The `BitsAndBytesConfig` lives **only** in `config.py` — no quantization config anywhere else. `qlora` is the default tier.

### 3. Train with the Module-3 script, unchanged

You don't write a new loop. `anvil/train_sft.py` already takes a `tier`; QLoRA is `tier="qlora"` with `use_lora=True`:

```python
from anvil.train_sft import train_sft

trainer = train_sft(tier="qlora", use_lora=True,
                    gradient_checkpointing=True, per_device_train_batch_size=1,
                    gradient_accumulation_steps=8)
```

The overrides flow onto the `SFTConfig` built by `config.sft_args(...)` (TRL v1 idioms: `max_length` and the training fields live on the `SFTConfig`; the tokenizer is passed as `processing_class` to the Trainer — never `tokenizer=` or `max_seq_length`). The trainer wires the LoRA `peft_config` from `config.lora_config()` because `use_lora=True`.

### 4. Measure the VRAM

Wrap the run with the peak-memory probe:

```python
import torch
torch.cuda.reset_peak_memory_stats()
trainer = train_sft(tier="qlora", use_lora=True, gradient_checkpointing=True,
                    per_device_train_batch_size=1, gradient_accumulation_steps=8)
print(f"peak VRAM: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
```

Compare it against `train_sft(tier="full", use_lora=True)` — the Module-4 LoRA path on the full bf16 base, which on a T4 sits right against the 16 GB ceiling.

### 5. Trigger and fix an OOM

Break it on purpose — big batch, checkpointing off — and watch it die:

```python
# This OOMs on a T4: large batch + no gradient checkpointing.
train_sft(tier="qlora", use_lora=True,
          gradient_checkpointing=False, per_device_train_batch_size=16)
# -> torch.OutOfMemoryError: CUDA out of memory.
```

Then fix it in order: gradient checkpointing on → batch back to 1 → `gradient_accumulation_steps=8` to recover the effective batch → if it still spikes, `optim="paged_adamw_8bit"`:

```python
train_sft(tier="qlora", use_lora=True,
          gradient_checkpointing=True,           # VRAM for ~25% time — lever #1
          per_device_train_batch_size=1,          # fewer resident activations
          gradient_accumulation_steps=8,          # effective batch = 1 x 8 = 8
          optim="paged_adamw_8bit")               # page optimizer state to CPU on spikes
```

### 6. Run the offline tests

From the repo root:

```bash
uv run pytest module-05/tests/
```

The smoke test runs on **CPU, no network**. It can't exercise the real 4-bit load (bitsandbytes needs CUDA), so it (a) asserts `qlora_bnb_config()` is built correctly — NF4 + double quant + bf16 compute — and (b) re-confirms LoRA still trains end-to-end on the tiny fixture (QLoRA *is* that LoRA run, on a 4-bit base). The real 4-bit load is the `@pytest.mark.gpu` test `test_qlora_loads_4bit_on_gpu`, skipped automatically without a CUDA device (force it on a GPU box with `ANVIL_GPU_TESTS=1`).

---

## Try it yourself

1. Swap `MODEL_ID` for a larger 7–8B Qwen3 base (if you have access) and confirm the QLoRA fine-tune *still* fits the T4. Compare the peak VRAM to the 4B run — the 1–8B happy path.
2. Measure the *time* overhead of QLoRA vs LoRA in bf16 (on a local ≥ 16 GB GPU, or a short rented A100 run). That gap is the cost of dequantizing 4-bit → bf16 on every matmul — "free VRAM, paid in time."

---

> Estimated cost: ~$0.00 / ~30–40 min on a free Colab/Kaggle T4 (June 2026 prices). This is the pivot module — the whole point is that the run is free. The rented-GPU path (RunPod ~$1.19/h, Lambda ~$1.99/h, Modal ~$2.50/h, June 2026) is for heavier jobs like GRPO in Module 10, not for a 4B QLoRA SFT; see Module 1's GPU cost notes.
