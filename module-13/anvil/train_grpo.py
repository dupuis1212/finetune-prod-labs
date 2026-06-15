"""Teach Anvil to reason with GRPO + verifiable rewards (Module 10).

GRPO (DeepSeekMath, arXiv 2402.03300) optimizes against a reward instead of demonstrations. The
trick that makes it work for tool-calling is **RLVR** — reinforcement learning from *verifiable*
rewards (Tülu 3, arXiv 2411.15124): the reward isn't a learned model, it's a deterministic checker.
A tool call is either valid + correctly-named + correctly-argued, or it isn't — so we can score it
exactly. That's the frozen ``reward_fn`` below; it reuses the same parser as the evaluator (eval.py),
so "correct" means the same thing when we train and when we grade.

Run it (heavy — the 💸 rented-GPU path may be needed; Unsloth claims ~80% less VRAM for GRPO):
``uv run --env-file .env python -m anvil.train_grpo``
"""
from __future__ import annotations

import json

from . import config, data, eval as ev


def reward_fn(completions, gold=None, **kwargs) -> list[float]:
    """Verifiable reward for a tool call (RLVR). Passed to ``GRPOTrainer(reward_funcs=[reward_fn])``.

    Per completion: 0.0 if no parseable call (when one is expected); a base 0.3 for emitting a valid
    call, +0.3 for the right function name, +0.4 for matching arguments → 1.0 for a perfect call.
    For a negative (gold is empty), 1.0 iff the model correctly makes NO call. ``gold`` arrives as a
    per-example kwarg (a JSON string) because it's a column of the GRPO dataset.
    """
    n = len(completions)
    golds = gold if gold is not None else [None] * n
    rewards = []
    for completion, gold_json in zip(completions, golds):
        text = completion if isinstance(completion, str) else _last_content(completion)
        gold_calls = json.loads(gold_json) if gold_json else []
        calls = ev.parse_tool_calls(text)
        if not gold_calls:
            rewards.append(1.0 if not calls else 0.0)
        elif not calls:
            rewards.append(0.0)
        else:
            name = ev.function_name_accuracy(text, gold_calls)
            args = ev.argument_match(text, gold_calls)
            rewards.append(0.3 + 0.3 * name + 0.4 * args)
    return rewards


def _last_content(completion) -> str:
    """GRPO may hand back conversational completions; pull the last assistant text."""
    if isinstance(completion, list) and completion:
        return completion[-1].get("content", "")
    return str(completion)


def train_grpo(*, tier: str = "full", use_lora: bool = True, data_limit: int | None = None,
               output_dir: str = "outputs/anvil-grpo", **arg_overrides):
    """GRPO-tune Anvil against the verifiable reward and return the trained GRPOTrainer."""
    from trl import GRPOTrainer

    model, tokenizer = config.get_model_and_tokenizer(tier)
    train_dataset = data.make_grpo_dataset("train", tokenizer, limit=data_limit)
    args = config.grpo_args(output_dir=output_dir, **arg_overrides)
    peft_config = config.lora_config() if use_lora else None

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[reward_fn],     # TRL 1.6.0: a LIST of reward functions
        args=args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(output_dir)
    return trainer


def main() -> None:
    trainer = train_grpo(tier="qlora", use_lora=True)
    print(f"Anvil (GRPO) saved. Final reward: "
          f"{trainer.state.log_history[-1].get('reward')}")


if __name__ == "__main__":
    main()
