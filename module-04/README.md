# Module 4 — LoRA: Train 1% of the Weights

Turns Module 3's full SFT run into a **LoRA** fine-tune. The base (`Qwen/Qwen3-4B-Base`) is frozen and we train two small matrices `B·A` per linear layer, so well under 1% of the weights update and the saved artifact is a few-MB adapter (`adapter_config.json` + `adapter_model.safetensors`) instead of a multi-GB checkpoint. The whole change is `config.lora_config()` (the frozen `LoraConfig`) plus a `use_lora=True` path in `train_sft` that passes `peft_config=` to `SFTTrainer` — you wrap the model, you don't rewrite training. The full step-by-step is in [`lab.md`](./lab.md).

## Key commands

```bash
# LoRA fine-tune on a GPU (T4 16 GB; base in bf16 — NOT quantized, that's Module 5)
uv run --env-file .env python -c "from anvil.train_sft import train_sft; \
  t = train_sft(tier='full', use_lora=True, data_limit=1500); t.model.print_trainable_parameters()"

# inspect the saved adapter (a few MB — only the adapter, base stays frozen and shared)
ls -lh outputs/anvil-sft/ && du -sh outputs/anvil-sft/
```

## Install

The repo uses **one shared root `pyproject.toml` + committed `uv.lock`** (Python 3.12). `uv sync` from the repo root installs the locked core training stack (`torch`, `transformers`, `trl`, `peft`, `datasets`, `accelerate`) — that's all this module needs; the base trains in bf16, no `bitsandbytes`. GPU / eval / serve tooling is installed **per runtime** on your GPU box or Colab, not locked here (each manages its own conflicting pins); see the commented list in the root `pyproject.toml` (e.g. Module 5 `bitsandbytes`, Module 13 `vllm`).

## Tests

Offline, no GPU, no network — runs a real 2-step LoRA SFT on the tiny fixture and checks the frozen `lora_config()` fields, that the base is frozen while only the adapter trains, and that the save writes an adapter:

```bash
# from the repo root
uv run pytest module-04/tests/
```
