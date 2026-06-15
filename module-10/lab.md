# Lab 10 — Teach Anvil to reason: GRPO with a verifiable reward

**Goal:** GRPO-tune Anvil with the frozen verifiable `reward_fn` on the prompt-only GRPO dataset
(`make_grpo_dataset("train", ...)` renders the `train` rows into `{prompt, gold}`), watch the
reward curve climb, prove the gain by re-running the Module-7 eval, and record the real GPU cost.

**You'll see:** mean reward rising over a few (dozen) steps, peak VRAM + wall-clock printed at the end,
and a base-vs-fine-tuned table where the GRPO variant holds or beats the DPO variant on JSON validity /
function-name accuracy / argument match — with no learned reward model, no critic, and no PPO.

**Observable result (a real GPU run):**

```bash
uv run --env-file .env python -m anvil.train_grpo
```

```text
{'reward': 0.34, 'reward_std': 0.21, 'step': 1}
{'reward': 0.51, 'reward_std': 0.19, 'step': 10}
{'reward': 0.68, 'reward_std': 0.16, 'step': 20}   # ← the reward curve climbs
...
Anvil (GRPO) saved. Final reward: 0.71
peak VRAM: 14.8 GB | wall-clock: 28 min
```

(Numbers are illustrative — measure your own; the reward should *trend up* and `reward_std` should
stay finite.)

---

## Step 1 — Setup

Start from the cumulative Module 10 state. The repo uses **one shared root venv + `pyproject.toml` +
`uv.lock`** (Python 3.12); the locked core (`trl==1.6.0`, `transformers==5.12.0`, `peft==0.19.1`,
`datasets==5.0.0`, `accelerate==1.14.0`) is all the **offline** path needs:

```bash
uv venv --python 3.12
uv sync                                   # installs the locked core
cp module-10/.env.example module-10/.env  # put your HF_TOKEN in it (never commit .env)
```

For a **real GPU run** (Colab/Kaggle T4, or a rented A100), layer the GPU-only tooling per the
`pyproject.toml` comments — these manage their own torch/trl pins, so they're installed per runtime,
not locked:

```bash
pip install bitsandbytes==0.49.2     # QLoRA 4-bit (CUDA only)   — Module 5
pip install unsloth==2026.6.7        # the free-T4 GRPO path (CUDA only, ~80% less VRAM) — Module 6
pip install vllm==0.23.0             # fast rollouts (use_vllm=True; CUDA only)
```

Confirm the GPU before training: `python -c "import torch; print(torch.cuda.get_device_name())"`.

## Step 2 — The reward is a verifiable checker, not a model (the frozen contract)

`anvil/train_grpo.py` ships the **frozen** `reward_fn(completions, gold=None, **kwargs) -> list[float]`
(06-FIL-ROUGE-SPEC §2). Per completion: `0.0` for no parseable call when one is expected; a base `0.3`
for a valid call, `+0.3` for the right name, `+0.4` for matching arguments → `1.0` for a perfect call;
for a negative (`gold` empty), `1.0` iff the model correctly makes NO call. It **reuses the Module-7
parser** — it imports `parse_tool_calls`, `function_name_accuracy`, `argument_match` from `eval.py`, so
"correct" means the same thing when Anvil trains and when it's graded. Do not duplicate the parsing.

## Step 3 — Configure the GRPOTrainer

`config.grpo_args(...)` builds the `GRPOConfig` — TRL v1 idioms only. Key knobs: `num_generations` (G,
the group size), `max_completion_length`, `use_vllm` (off for CPU/CI, on for a real GPU). Constraint:
the effective batch (`per_device_train_batch_size × gradient_accumulation_steps × world_size`) must be
divisible by `num_generations`. `train_grpo` then wires the trainer:

```python
trainer = GRPOTrainer(
    model=model,
    reward_funcs=[reward_fn],     # TRL 1.6.0: a LIST of reward functions
    args=args,
    train_dataset=train_dataset,  # PROMPTS ({prompt, gold}), not (chosen, rejected)
    processing_class=tokenizer,   # never tokenizer=
    peft_config=peft_config,
)
```

## Step 4 — Load the policy (reuse the frozen factory)

The policy comes from `config.get_model_and_tokenizer(tier="qlora")` (M5) — 4-bit NF4 base + a LoRA
adapter, to fit a free T4 — or `tier="unsloth"` (M6). Don't re-declare the `BitsAndBytesConfig`; it
lives in `config.py`. For the real run: `train_grpo(tier="qlora", use_lora=True)` (the `main()` default).

## Step 5 — Train and read the reward curve

`trainer.train()` logs the mean `reward` each step in `trainer.state.log_history`. It should climb as
Anvil produces more parseable, correctly-named, correctly-argued calls. Measure peak VRAM with
`torch.cuda.max_memory_allocated()` and record the wall-clock. Pass `use_vllm=True` to accelerate the
rollouts (the dominant cost).

## Step 6 — 💸 Rented-GPU path (if the free T4 won't hold)

GRPO generates G completions per prompt **every step** — the rollouts dominate VRAM and time, so this
is the heaviest lab in the course. If you OOM or iterate too slowly on a free T4 even with Unsloth,
switch to a rented A100 (RunPod ~$1.19/h, Lambda ~$1.99/h, Modal ~$2.50/h billed by the second — *as of
June 2026*, re-check each provider). The rule (decision F5): **smoke-test the config on the free T4**
(small G, 5–10 steps), then **rent an A100 for the run that counts** — the dollar or two buys hours.

## Step 7 — Re-evaluate (Module 7) and log the delta

Run the frozen `eval.compare_base_vs_finetuned(base, tuned, tokenizer, rows)` with the **DPO variant as
`base`** (the baseline) and the **GRPO variant as `tuned`** — the `{"base": ..., "finetuned": ...}` table
it returns *is* the GRPO-vs-DPO delta on `valid_json` / `fn_acc` / `arg_match`. This is the number
that ships in Anvil's model card (M14).

## Step 8 — Test it (offline, no GPU, no network)

The smoke test runs the **real** `GRPOTrainer` for 2 steps on the tiny in-repo Qwen3 fixture with
`use_vllm=False`, plus a pure unit test of `reward_fn` (a perfect call → 1.0, a wrong name → partial,
prose → 0.0, correct abstention → 1.0):

```bash
uv run pytest module-10/tests/
# 4 passed
```

It needs none of the GPU extras — it runs on the locked core alone, deterministically, with
`local_files_only=True`. The CUDA/vLLM real run is exercised only on a GPU box (the `train_grpo` real
path); the offline suite stays green in CI without a GPU (decision F14).

## Try it yourself (not graded)

1. Vary `num_generations` (4 → 16) and watch the effect on the reward curve **and** on time/VRAM —
   quantify the trade-off: a larger group buys a better baseline, but every extra sample is another
   rollout to pay for.
2. Harden `reward_fn` to binary (1.0/0.0, drop the partial credit) and see whether learning starts
   more slowly — the sparse-signal problem that staged reward shaping is designed to fix.

## What this lab does NOT do

- **No learned reward model** — the reward is the verifiable `reward_fn` (RLVR). That's the point.
- **No PPO** — GRPO only; PPO is named as history (`trl.experimental.ppo`), never imported.
- **No mergekit/merge** (M11), **no GGUF/AWQ/GPTQ or `merge_and_unload`** (M12), **no vLLM serving**
  (M13 — here vLLM is a rollout engine for training only), **no Hub publish** (M14).
- **No R1-style long reasoning chains** — Anvil refines its tool-calling; it isn't a math model.

> Estimated cost: ~\$0.00 / ~25–35 min on a free Colab/Kaggle T4 (Unsloth, ~80% less VRAM GRPO) if it
> fits; otherwise ~\$0.50–\$2 / ~20–40 min on a rented A100 (June 2026 prices; see Module 1's GPU cost
> notes). Smoke-test free, rent only the run that counts.

Verified against **trl 1.6.0, transformers 5.12.0, peft 0.19.1** (June 2026).
