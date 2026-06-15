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


# --- the DPO family (Module 9): one dispatcher, four methods ----------------------------
# Decision tree (data you have -> method to reach for):
#   * pairwise (prompt, chosen, rejected) + already SFT'd  -> DPO   (the safe default)
#   * pairwise, but you want to SKIP a separate SFT pass    -> ORPO  (monolithic, reference-free)
#   * only thumbs-up/down on single completions            -> KTO   (unpaired binary labels)
#   * pairwise, want reference-free + length-normalized     -> SimPO (via CPO, loss_type="simpo")
# KTO is STABLE in TRL 1.6.0 (top-level); ORPO and CPO/SimPO live in trl.experimental (set
# TRL_EXPERIMENTAL_SILENCE=1 to mute the import warning).
PREFERENCE_METHODS = ("dpo", "orpo", "kto", "simpo")


def train_preference(method: str = "dpo", *, tier: str = "full", use_lora: bool = True,
                     data_limit: int | None = None, output_dir: str | None = None,
                     **arg_overrides):
    """Align Anvil with one of DPO / ORPO / KTO / SimPO and return the trained trainer."""
    method = method.lower()
    if method not in PREFERENCE_METHODS:
        raise ValueError(f"method must be one of {PREFERENCE_METHODS}, got {method!r}")
    if method == "dpo":
        return train_dpo(tier=tier, use_lora=use_lora, data_limit=data_limit,
                         output_dir=output_dir or "outputs/anvil-dpo", **arg_overrides)

    model, tokenizer = config.get_model_and_tokenizer(tier)
    peft_config = config.lora_config() if use_lora else None
    out = output_dir or f"outputs/anvil-{method}"
    common = dict(output_dir=out, max_length=1024, per_device_train_batch_size=4,
                  gradient_accumulation_steps=2, num_train_epochs=1, learning_rate=5e-6,
                  logging_steps=10, save_strategy="epoch", seed=0, report_to=[])
    common.update(config._precision_kwargs())  # bf16 on Ampere+, fp16 on T4, neither on CPU
    common.update(arg_overrides)

    if method == "orpo":
        from trl.experimental.orpo import ORPOConfig, ORPOTrainer
        dataset = data.make_preference_dataset("train", tokenizer, limit=data_limit)
        args, Trainer = ORPOConfig(beta=0.1, **common), ORPOTrainer
    elif method == "kto":
        from trl import KTOConfig, KTOTrainer
        dataset = data.make_kto_dataset("train", tokenizer, limit=data_limit)
        args, Trainer = KTOConfig(beta=0.1, **common), KTOTrainer
    else:  # simpo, implemented as CPO with loss_type="simpo"
        from trl.experimental.cpo import CPOConfig, CPOTrainer
        dataset = data.make_preference_dataset("train", tokenizer, limit=data_limit)
        args = CPOConfig(loss_type="simpo", cpo_alpha=0.0, simpo_gamma=0.5, **common)
        Trainer = CPOTrainer

    trainer = Trainer(model=model, args=args, train_dataset=dataset,
                      processing_class=tokenizer, peft_config=peft_config)
    trainer.train()
    trainer.save_model(out)
    return trainer


def main() -> None:
    trainer = train_dpo(tier="qlora", use_lora=True)
    print(f"Anvil (DPO) saved. Final loss: {trainer.state.log_history[-1].get('train_loss')}")


if __name__ == "__main__":
    main()
