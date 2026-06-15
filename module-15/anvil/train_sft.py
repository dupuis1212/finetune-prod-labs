"""Anvil v0 — supervised fine-tuning (Module 3).

SFT teaches the *format*: next-token loss on demonstrations of the behavior we want — here, emitting
a valid ``<tool_call>`` (or a clean refusal) given a user request and tools. This single
``train_sft`` function carries Anvil through Modules 3-6 by varying ``tier``/``use_lora``:
  * M3 full SFT  : ``train_sft(tier="full", use_lora=False)``
  * M4 LoRA      : ``train_sft(tier="full", use_lora=True)``     (adds peft_config; M4 adds lora_config)
  * M5 QLoRA     : ``train_sft(tier="qlora", use_lora=True)``
  * M6 Unsloth   : ``train_sft(tier="unsloth", use_lora=True)``

Run it: ``uv run --env-file .env python -m anvil.train_sft``
"""
from __future__ import annotations

from . import config, data


def train_sft(*, tier: str = "full", use_lora: bool = False, data_limit: int | None = None,
              output_dir: str = "outputs/anvil-sft", **arg_overrides):
    """Fine-tune Anvil with SFT and return the SFTTrainer (already trained).

    ``use_lora`` requires ``anvil.config.lora_config`` (introduced in Module 4); Module 3 trains the
    full weights (``use_lora=False``).
    """
    from trl import SFTTrainer

    model, tokenizer = config.get_model_and_tokenizer(tier)
    train_dataset = data.load_sft_dataset("train", tokenizer, limit=data_limit)
    args = config.sft_args(output_dir=output_dir, **arg_overrides)

    peft_config = None
    if use_lora:
        if not hasattr(config, "lora_config"):
            raise RuntimeError("use_lora=True needs config.lora_config() — that arrives in Module 4")
        peft_config = config.lora_config()

    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        processing_class=tokenizer,   # TRL v1: processing_class, never tokenizer=
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(output_dir)
    return trainer


def main() -> None:
    trainer = train_sft(tier="full", use_lora=False)
    print(f"Anvil v0 (SFT) saved. Final train loss: {trainer.state.log_history[-1].get('train_loss')}")


if __name__ == "__main__":
    main()
