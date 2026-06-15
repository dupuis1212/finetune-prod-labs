"""Align Anvil with DPO (Module 8) — prefer the right tool call, concisely.

Direct Preference Optimization (arXiv 2305.18290) trains on ``(prompt, chosen, rejected)`` triples:
make the chosen completion more likely than the rejected one, relative to a frozen reference model.
No reward model, no online rollouts — that's why it's the default alignment method in 2026 (PPO is
historical, now in ``trl.experimental.ppo``).

Run it: ``uv run --env-file .env python -m anvil.train_dpo``
"""
from __future__ import annotations

from . import config, data


def train_dpo(*, tier: str = "full", use_lora: bool = True, data_limit: int | None = None,
              output_dir: str = "outputs/anvil-dpo", beta: float = 0.1, **arg_overrides):
    """DPO-tune Anvil and return the trained DPOTrainer.

    By default we start from a LoRA adapter (``use_lora=True``) — preference tuning on top of the SFT
    behavior. The reference model is created automatically (a frozen copy; for PEFT, the base without
    the adapter), so we don't pass one explicitly.
    """
    from trl import DPOTrainer

    model, tokenizer = config.get_model_and_tokenizer(tier)
    train_dataset = data.make_preference_dataset("train", tokenizer, limit=data_limit)
    args = config.dpo_args(output_dir=output_dir, beta=beta, **arg_overrides)
    peft_config = config.lora_config() if use_lora else None

    trainer = DPOTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(output_dir)
    return trainer


def main() -> None:
    trainer = train_dpo(tier="qlora", use_lora=True)
    print(f"Anvil (DPO) saved. Final loss: {trainer.state.log_history[-1].get('train_loss')}")


if __name__ == "__main__":
    main()
