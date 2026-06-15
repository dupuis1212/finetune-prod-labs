# Module 10 — Teach It to Reason: GRPO and Verifiable Rewards (RLVR)

This module adds `anvil/train_grpo.py`: Anvil now learns from a **verifier, not a label**. A
`GRPOTrainer` (TRL, stable) samples a *group* of completions per prompt, scores each with the frozen
verifiable `reward_fn` — `1.0` for a parseable tool call with the right name and valid args, partial
credit for valid JSON, `0.0` otherwise — and pushes Anvil toward the higher-reward completions relative
to the group mean. No critic, no learned reward model (that's **RLVR** — Reinforcement Learning with
Verifiable Rewards). The reward reuses the Module-7 parser, so "correct" means the same thing when Anvil
trains and when it's graded. This is the **heaviest lab in the course**: GRPO *generates* during
training (rollouts), so it ships a 💸 rented-GPU path alongside the free-T4 (Unsloth) one.

## Key commands

Install: the repo uses **one shared root venv + `pyproject.toml` + `uv.lock`** (Python 3.12). The locked
core (`trl==1.6.0`, `transformers==5.12.0`, `peft==0.19.1`, `datasets==5.0.0`, `accelerate==1.14.0`) is
all the offline path needs. GPU/eval/serve tooling is installed **per runtime** (it manages its own
torch/trl pins — see the `pyproject.toml` comments), not co-locked:

```bash
uv venv --python 3.12
uv sync                                   # locked core (offline path)
cp module-10/.env.example module-10/.env  # add your HF_TOKEN (never commit .env)

# Real GPU run only (CUDA), per pyproject comments:
pip install bitsandbytes==0.49.2          # QLoRA 4-bit (M5)
pip install unsloth==2026.6.7             # free-T4 GRPO path, ~80% less VRAM (M6)
pip install vllm==0.23.0                  # fast rollouts (use_vllm=True)
```

GRPO-tune Anvil (needs a CUDA GPU — T4 or rented A100):

```bash
uv run --env-file .env python -m anvil.train_grpo
```

## Run the offline tests

The smoke test runs the **real** `GRPOTrainer` for 2 steps on the tiny in-repo Qwen3 fixture
(`use_vllm=False`) plus a pure unit test of `reward_fn` — **no GPU, no network**, deterministic:

```bash
uv run pytest module-10/tests/
# 4 passed
```

It needs none of the GPU extras; it runs on the locked core alone (decision F14 — CI stays green without
a GPU).

See `lab.md` for the step-by-step and the cost line. Verified against **trl 1.6.0** (June 2026).
