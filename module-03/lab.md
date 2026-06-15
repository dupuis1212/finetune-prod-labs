# Module 3 lab — Forge Anvil v0 with SFT

**Objective:** fine-tune `Qwen/Qwen3-4B-Base` into Anvil v0 with `SFTTrainer`/`SFTConfig` (TRL v1 idioms), save the checkpoint, and show the tool-call generation go from broken (base) to a valid `<tool_call>` (Anvil v0), plus a falling loss curve.

**Observable result:**

```bash
uv run --env-file .env python -m anvil.train_sft
```

prints, after training on the `train` split (on a T4):

```text
Anvil v0 (SFT) saved. Final train loss: 0.43
```

and writes the checkpoint to `outputs/anvil-sft/`. The notebook then renders one tool-call prompt and generates with both models:

```text
=== BASE (Qwen3-4B-Base) ===
Sure! To get the weather you'd call the weather API... {"city": "Paris", maybe units}

=== ANVIL v0 (after SFT) ===
<tool_call>
{"name": "get_weather", "arguments": {"city": "Paris"}}
</tool_call>
```

(Numbers are illustrative — your final loss depends on seed, sample, and hyperparameters.)

---

## Steps

### 1. Set up

The labs share **one root `pyproject.toml` and committed `uv.lock`** (see the repo root). The locked core is everything SFT needs — `trl==1.6.0`, `transformers==5.12.0`, `peft==0.19.1`, `datasets==5.0.0`, `accelerate==1.14.0`, `torch==2.12.0` (Python 3.12). `bitsandbytes` is **not** required here — that's Module 5's QLoRA.

```bash
uv sync                      # installs the locked core from the repo root
cp module-03/.env.example module-03/.env   # then set HF_TOKEN (never commit .env)
```

`HF_TOKEN` is needed to download `Qwen/Qwen3-4B-Base` (Apache-2.0, not gated). On Colab/Kaggle, confirm a T4 is attached. Note: `trl` "v1" is the shipped 1.x line on PyPI (we pin `1.6.0`); do **not** pin `trl==1.0`.

### 2. The frozen factory — `anvil/config.py`

`get_model_and_tokenizer(tier)` is the **only** place a model is loaded. `MODEL_ID = "Qwen/Qwen3-4B-Base"` (fallback `HuggingFaceTB/SmolLM3-3B`), with no hard-coded model id anywhere else.

- `tier="full"` → loads the BF16 base from the Hub.
- `tier="tiny"` → loads the offline CPU test fixture with `local_files_only=True`.
- `tier="qlora"` / `"unsloth"` → raise a clear `ValueError` (they arrive in Modules 5 and 6).

It always sets a `pad_token` (base models often ship none, and batching breaks without one). `sft_args(output_dir, **overrides)` builds the `SFTConfig`: `max_length=1024`, `completion_only_loss=True`, `learning_rate=2e-4`, `num_train_epochs=1`, `per_device_train_batch_size=8`, `gradient_accumulation_steps=2`, `seed=0`, `report_to=[]`. **This file is frozen** — Modules 4–15 reuse its signature.

### 3. Run SFT — `anvil/train_sft.py`

`train_sft(tier="full", use_lora=False)` loads `(model, tokenizer)` from the factory, loads the `train` split via `data.load_sft_dataset("train", tokenizer)` (which returns `prompt`/`completion` string columns), builds the config with `sft_args(...)`, and instantiates:

```python
SFTTrainer(model=model, args=args, train_dataset=train_dataset,
           processing_class=tokenizer, peft_config=None)
```

then `trainer.train()` and `trainer.save_model(output_dir)`. Run it:

```bash
uv run --env-file .env python -m anvil.train_sft
```

`use_lora=True` raises a clear `RuntimeError` pointing at Module 4 (the LoRA path is real, just not wired yet).

### 4. Before/after generation

Render one tool-call prompt with `data.render_prompt(row, tokenizer)` (chat template, `add_generation_prompt=True`), then `model.generate(...)` with the base model and with Anvil v0. The base rambles in prose; Anvil v0 emits a valid `<tool_call>` block. This is qualitative (one example) — the frozen task-grounded metrics arrive in Module 7.

### 5. Plot the loss curve

Pull `trainer.state.log_history`, plot `loss` vs `step`, and save a PNG. You're looking for a healthy descent (drops fast, then flattens). The lab keeps `report_to=[]` so it stays offline-friendly; set `report_to=["wandb"]` + `WANDB_API_KEY` for live curves.

### 6. Offline tests

The smoke test loads the `tier="tiny"` fixture, builds `SFTConfig`/`SFTTrainer` with `processing_class=`, runs 2 real steps over 8 examples, and asserts the loss is finite and `save_model` wrote a directory — all on CPU, deterministic, no network:

```bash
uv run pytest module-03/tests/
```

---

## Try it yourself

1. Vary `learning_rate` (e.g. `5e-6` vs `5e-4`) and watch the loss curve — one goes nearly flat, the other oscillates/diverges. Match it to the diagnostic diagram in the article.
2. Toggle `completion_only_loss=False` then `True`, retrain, and compare the before/after generation — see what masking the prompt does to what Anvil learns.

---

> Estimated cost: ~$0.00 / ~20–40 min on a free Colab/Kaggle T4 for a subsampled full SFT (June 2026 prices; full-scale full fine-tuning of a 4B model does not fit 16 GB — that's why the lab subsamples here and PEFT takes over in Modules 4–5; see Module 1's GPU cost notes). The offline smoke test runs in a few seconds on CPU with `uv run pytest module-03/tests/`.
