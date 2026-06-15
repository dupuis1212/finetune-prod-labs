# Module 4 lab — LoRA: train 1% of the weights

**Objective:** convert Module 3's SFT run to LoRA by adding only `config.lora_config()` and the `use_lora=True` path, then prove with numbers that well under 1% of the weights train and the saved adapter is a few MB.

**Observable result:** `train_sft(use_lora=True)` wraps Qwen3-4B-Base with `get_peft_model`, `print_trainable_parameters()` reports a `trainable%` far below 1%, and `save_model` writes an `adapter_config.json` + `adapter_model.safetensors` (a few MB) instead of a multi-GB checkpoint. The offline smoke test verifies the whole plumbing with no GPU and no network.

This module's `anvil/` package is the cumulative snapshot through Module 4: Module 1's `baseline.py`, Module 2's `data.py`, Module 3's `config.py` + `train_sft.py`, now extended with `lora_config()` and the `use_lora=True` path. It still passes every smoke test for modules ≤ 4.

---

## Setup

The repo uses **one shared root `pyproject.toml` + committed `uv.lock`** (Python 3.12). The pins that matter here are already locked: `peft==0.19.1`, `trl==1.6.0`, `transformers==5.12.0`, `datasets==5.0.0`, `accelerate==1.14.0`, `torch==2.12.0`. No `bitsandbytes` is needed in this module — 4-bit quantization is Module 5; here the base loads in **bf16**.

```bash
# from the repo root
uv sync                                  # installs the locked core stack
cp module-04/.env.example module-04/.env # then paste your HF_TOKEN (never commit .env)
```

A free Colab/Kaggle **T4 (16 GB)** is enough for the GPU steps (the base is full-precision bf16, not quantized).

---

## Steps

**1. Freeze `lora_config()` (`anvil/config.py`).** This is the one place a `LoraConfig` is constructed — the frozen contract for the rest of the course:

```python
def lora_config(r: int = 16, lora_alpha: int = 32, lora_dropout: float = 0.05):
    from peft import LoraConfig
    return LoraConfig(
        r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
        target_modules="all-linear", bias="none", task_type="CAUSAL_LM",
    )
```

`r=16`, `lora_alpha=32` → effective scale `alpha/r = 2.0` (the `alpha = 2r` heuristic). `target_modules="all-linear"` adapts attention **and** MLP layers; `task_type="CAUSAL_LM"` is mandatory for a decoder LM.

**2. Wire the LoRA path into `train_sft` (`anvil/train_sft.py`).** `train_sft` is unchanged from Module 3 except for one line of intent — when `use_lora=True`, it builds the `peft_config` and passes it to the trainer:

```python
peft_config = config.lora_config() if use_lora else None
trainer = SFTTrainer(
    model=model, args=args, train_dataset=train_dataset,
    processing_class=tokenizer,   # TRL v1: never tokenizer=
    peft_config=peft_config,      # SFTTrainer wraps the model with get_peft_model
)
```

You don't rewrite training; you wrap the model. Same `SFTConfig` (`sft_args()`), same `processing_class`, same data as Module 3.

**3. Run the LoRA fine-tune (GPU).** On a T4, load the base in bf16 (`tier="full"`) and train it as a LoRA adapter:

```python
from anvil.train_sft import train_sft

trainer = train_sft(tier="full", use_lora=True, data_limit=1500)
trainer.model.print_trainable_parameters()
```

**4. Read the trainable %.** `print_trainable_parameters()` is the proof of the module — for Qwen3-4B at `r=16` / `all-linear`, the `trainable%` lands well under 1%. The exact figure depends on `r` and `target_modules`.

**5. Measure the adapter on disk.** `train_sft` calls `save_model(output_dir)`. A LoRA run writes only the adapter:

```bash
ls -lh outputs/anvil-sft/    # adapter_config.json + adapter_model.safetensors
du -sh outputs/anvil-sft/    # a few MB — only the adapter is saved; the base stays frozen and shared
```

Contrast that with the multi-GB full checkpoint Module 3 produced. The base isn't in here — `adapter_config.json` records `base_model_name_or_path` so the adapter knows which base it's bound to.

**6. Run the offline smoke test.** No GPU, no network — it runs a real 2-step LoRA SFT on the tiny fixture and asserts the adapter wraps the model and only an adapter is saved:

```bash
uv run pytest module-04/tests/
```

The three checks: `lora_config()` returns the frozen fields (`r=16`, `lora_alpha=32`, `all-linear`, `CAUSAL_LM`); a LoRA run trains a small fraction of params with the base frozen; and `save_model` writes `adapter_config.json` (an adapter, not full weights).

Expected output (trimmed):

```text
test_lora_config_fields PASSED
test_lora_trains_a_small_fraction_offline PASSED
test_lora_saves_only_an_adapter PASSED
3 passed
```

The smoke test doesn't print a `trainable%` line — it *asserts* one (`trainable/total < 0.5`) on the tiny fixture. If you want the number, call `print_trainable_parameters()` on the wrapped model yourself: on the tiny fixture it reports `trainable params: 31,232 || all params: 63,680 || trainable%: ~49` (a ~32k-param toy, so the percentage is loose). The shape is what matters: the base is frozen, only `A`/`B` train, and only an adapter is saved. On the real 4B base (Step 3) the `trainable%` drops well under 1%.

---

## Try it yourself

1. **Hold the scale, grow the rank.** Pass `r=64` *and* `lora_alpha=128` to keep `alpha/r = 2.0`, re-run, and compare `trainable%`, adapter size, and tool-call quality. Then change `r` *without* touching `alpha` and watch the behavior shift — that's the scale moving, not just capacity.
2. **Attention-only.** Build the config with `target_modules=["q_proj", "v_proj"]` instead of `"all-linear"`, and compare the `trainable%` and quality. How much do the MLP layers buy you?

---

## What this lab does *not* do (on purpose)

No 4-bit quantization / QLoRA — the base stays bf16 (Module 5; no `BitsAndBytesConfig`, no `prepare_model_for_kbit_training`). No full task-grounded evaluation — the quality read is indicative; the official base-vs-tuned table is Module 7. No end-to-end `merge_and_unload` to a servable format (Module 12). No Hub push or model card (Module 14), no Unsloth (Module 6), no DPO/GRPO (Module 8+).

> Estimated cost: ~$0.00 / ~20–40 min on a free Colab/Kaggle T4 (June 2026 prices). LoRA SFT of a 4B base in bf16 fits on a 16 GB T4 — slower than QLoRA, but free. If you hit OOM in full bf16, that's exactly the wall Module 5's QLoRA removes; the offline smoke test needs no GPU at all (`uv run pytest module-04/tests/`).
