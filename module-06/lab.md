# Module 6 lab — Go Faster: Unsloth and Config-as-Code (Axolotl)

**Objective:** replay Module 5's QLoRA through Unsloth (`tier="unsloth"`), measure the speedup and VRAM drop on the same free T4, and provide an equivalent Axolotl YAML — without making either one a required path (the default stays `tier="qlora"`).

**Observable result:** training runs, the loss goes down, and you print a comparison of wall-clock and peak VRAM for `tier="qlora"` vs `tier="unsloth"`:

```bash
# in the T4 notebook, after both runs:
print(comparison_table)
```

```text
tier      wall-clock    peak VRAM
qlora     31m 40s       14.8 GB     (Module 5 replay)
unsloth   15m 10s        9.6 GB     (~2.1x faster, ~35% less peak VRAM — on my T4)
```

> Numbers are illustrative. Measure your own — the speedup depends on the GPU, sequence length, batch size, and the exact `unsloth` version. Report it as "on my run," dated.

## Before you start

- A free **Colab/Kaggle T4 (16 GB)** runtime, or any local NVIDIA GPU ≥ 16 GB. **Unsloth needs CUDA** — no CPU/Apple Silicon for the real run.
- `HF_TOKEN` in your environment (`.env` copied from `.env.example`, or a Colab secret) to download `Qwen/Qwen3-4B-Base`.
- Modules 1–5 done: the `anvil` package already carries `config.py` (`get_model_and_tokenizer`, `lora_config`, `sft_args`, the `qlora` tier), `data.py` (chat-template formatting), and `train_sft.py` (the `SFTTrainer`/`SFTConfig` flow).

## Steps

**1 — Install the accelerators on top of the core stack.** The repo locks the core training stack in the root `pyproject.toml` + `uv.lock`; GPU tooling is installed per-runtime. On your T4:

```bash
uv pip install "unsloth==2026.6.7"     # CUDA only; brings its own compatible trl
uv pip install "axolotl==0.17.0"       # optional — only for the config-as-code path
```

Confirm the GPU with `torch.cuda.get_device_name()` (you want a T4). Re-check both PyPI versions on the day you run this — Unsloth especially ships fast, and its PyPI version is date-style (`2026.6.7`), not a GitHub `v0.1.x-beta` tag.

**2 — Implement the `unsloth` tier (the frozen increment).** In `anvil/config.py`, `get_model_and_tokenizer` routes `tier="unsloth"` to its own loader at the top of the function:

```python
if tier == "unsloth":
    return _load_unsloth()  # different API (FastLanguageModel) — handled separately
```

`_load_unsloth()` loads the base + tokenizer via `FastLanguageModel.from_pretrained(model_name=MODEL_ID, max_seq_length=2048, load_in_4bit=True, dtype=None)` and re-raises a clear `RuntimeError` if Unsloth isn't installed. `config.py` also ships an optional `unsloth_lora(model, r, lora_alpha)` helper that attaches adapters with `FastLanguageModel.get_peft_model(...)` — but `train_sft(tier="unsloth", use_lora=True)` does **not** call it: `_load_unsloth()` only loads the model, and `SFTTrainer` then applies LoRA from `peft_config=config.lora_config()`, the same PEFT path every other tier uses. Copy these signatures verbatim from a **current official Unsloth notebook** for Qwen3-4B — they move between releases. All model/PEFT choices stay in `config.py`.

**3 — Replay the training, unchanged.** `train_sft.py` calls `get_model_and_tokenizer(tier)` and feeds the model to the standard `SFTTrainer` (TRL v1: `processing_class`, `max_length`):

```python
from anvil.train_sft import train_sft
trainer = train_sft(tier="unsloth", use_lora=True)
```

Do **not** regress to `tokenizer=` or `max_seq_length` on the `SFTConfig`, even if a notebook you copied shows them.

**4 — Measure the speedup.** Wrap each run in `torch.cuda.reset_peak_memory_stats()` and a wall-clock timer, for `tier="qlora"` (the Module-5 replay) and `tier="unsloth"`, then read `torch.cuda.max_memory_allocated()` and print the comparison table above. Comment honestly: "on my T4, ~X.X× faster, ~NN% less peak VRAM — your mileage varies."

**5 — Run the equivalent Axolotl recipe (optional side road).** The repo ships `configs/anvil-qlora.yml`: the same base, QLoRA, LoRA rank, completion-only loss, and hyperparameters as the TRL path, expressed declaratively. Axolotl reads the conversation from disk, so first emit the `messages`-shaped export (same `row_to_messages` transform as the Python path), then launch:

```bash
PYTHONPATH=module-06 python data/build_axolotl_messages.py   # -> data/anvil_messages_train.jsonl
axolotl train configs/anvil-qlora.yml   # CUDA GPU + `pip install axolotl==0.17.0`
```

Expected result: the same kind of LoRA adapter, produced from one declarative file. Verify the YAML keys and the CLI form against the Axolotl 0.17.0 docs at run time — the schema evolves.

**6 — Run the offline tests.** The smoke test never touches a GPU; it checks the vendor-neutral plumbing (an actionable error when Unsloth is absent, and the Axolotl recipe matching the TRL run). From the repo root:

```bash
uv run pytest module-06/tests/
```

The accelerated run is a `gpu`-marked test, skipped cleanly when no CUDA device is present — CI stays green without a GPU, and Axolotl is never required to run the suite.

## Try it yourself

1. Actually launch the Axolotl run (step 5) and compare its adapter and wall-clock to the Unsloth run and the bare-TRL run. Confirm all three produce the same kind of artifact.
2. Measure Unsloth's speedup on a **longer sequence** or a **one-notch-bigger model** — the gain depends on the workload. Quantify where Unsloth helps most.

## What this lab does NOT do

- No mandatory switch — `tier="qlora"` stays the default; Unsloth and Axolotl are options.
- No GRPO (Module 10) — we state the "80% less VRAM for GRPO" claim and forward-reference it.
- No formal evaluation (Module 7) — we watch speed, VRAM, and the loss going down, not base-vs-fine-tuned quality.
- No `merge_and_unload` / GGUF / AWQ / GPTQ / serving (Modules 12–13) — the Unsloth artifact is the same 4-bit base + adapter, so the tail is unchanged.

> Estimated cost: ~$0.00 / ~15 min for the Unsloth run on a free Colab/Kaggle T4 (June 2026 prices) — roughly ~16 min less than the `tier="qlora"` replay on the same T4. The offline smoke test costs nothing and needs no GPU.
