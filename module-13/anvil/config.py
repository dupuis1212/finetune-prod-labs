"""Anvil's model/tokenizer factory and training config — the ONE place model choices live (M3).

Every script gets its model through ``get_model_and_tokenizer(tier)`` so that quantization and
precision decisions live in exactly one spot. Tiers grow as the course does:
  * ``"full"``  — full-precision base (Module 3: full SFT, or a LoRA base in Module 4)
  * ``"tiny"``  — the offline test fixture (CPU, no network)
  * ``"qlora"`` — 4-bit NF4 base for QLoRA (added in Module 5)
  * ``"unsloth"`` — Unsloth's FastLanguageModel (added in Module 6)

``MODEL_ID`` is the single source of truth for the base model; never hard-code it elsewhere.
"""
from __future__ import annotations

import pathlib

MODEL_ID = "Qwen/Qwen3-4B-Base"                 # Apache-2.0, base (we teach the behavior ourselves)
FALLBACK_MODEL_ID = "HuggingFaceTB/SmolLM3-3B"  # Apache-2.0 alternative


def _precision_kwargs() -> dict:
    """Pick the precision the hardware actually supports: bf16 on Ampere+ (A100/L4), fp16 on older
    CUDA (the free T4 has no bf16 tensor cores — the classic dtype trap), and neither on CPU (so the
    config builds and the offline smoke tests run anywhere). Handled in one place so no script hard-
    codes bf16 and crashes on a T4 or a CPU runner."""
    import torch

    if torch.cuda.is_available():
        return {"bf16": True} if torch.cuda.is_bf16_supported() else {"fp16": True}
    return {"bf16": False, "fp16": False}  # CPU: precision OFF (bf16 default None auto-detects -> crashes on a CPU box)


def _tiny_dir() -> str:
    here = pathlib.Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / "tests" / "fixtures" / "tiny-qwen3"
        if (cand / "config.json").exists():
            return str(cand)
    raise FileNotFoundError("tiny fixture not found (run tests/fixtures/build_tiny.py)")


def qlora_bnb_config():
    """The bitsandbytes 4-bit config that makes Anvil fit a free 16 GB T4 (Module 5, QLoRA).

    Paper: arXiv 2305.14314. This is *training-time* quantization (on the fly, no calibration) —
    NOT a deployment format (that's GGUF/AWQ/GPTQ in Module 12). The four knobs that matter:
      * ``load_in_4bit`` — store base weights in 4 bits (~4x less VRAM)
      * ``bnb_4bit_quant_type="nf4"`` — NF4, the better 4-bit type for normally-distributed weights
      * ``bnb_4bit_use_double_quant=True`` — quantize the quantization constants too (a bit more saving)
      * ``bnb_4bit_compute_dtype=bfloat16`` — dequantize to bf16 for the matmuls
    Constructing this object needs no GPU; *using* it (loading a model) needs CUDA + bitsandbytes.
    """
    import torch
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )


def get_model_and_tokenizer(tier: str = "qlora"):
    """Return ``(model, tokenizer)`` for a tier. ``"qlora"`` is the default — the free-GPU happy path.

    Tiers: ``"qlora"`` (4-bit base + LoRA; needs CUDA), ``"full"`` (full precision), ``"tiny"`` (the
    offline test fixture), ``"unsloth"`` (the optional accelerator; needs CUDA). The tokenizer always
    gets a pad token (base models often ship none) so batching/collation work.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if tier == "unsloth":
        return _load_unsloth()  # different API (FastLanguageModel) — handled separately

    kbit = False
    if tier == "tiny":
        model_id, kwargs, local = _tiny_dir(), {"dtype": torch.float32}, True
    elif tier == "full":
        model_id, kwargs, local = MODEL_ID, {"dtype": torch.bfloat16}, False
    elif tier == "qlora":
        model_id, local = MODEL_ID, False
        kwargs = {"dtype": torch.bfloat16, "quantization_config": qlora_bnb_config()}
        kbit = True
    else:
        raise ValueError(f"Unknown tier {tier!r} (use 'qlora'/'full'/'unsloth'/'tiny')")

    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=local)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, local_files_only=local, **kwargs)
    if kbit:
        # Prepare a k-bit (4-bit) model for training: enables gradient checkpointing, casts
        # layernorms to fp32, makes inputs require grad so the LoRA adapter can train on top.
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model)
    return model, tokenizer


def sft_args(output_dir: str = "outputs/anvil-sft", **overrides):
    """Build the SFTConfig for Anvil's SFT. TRL v1 idioms only: ``max_length`` (never
    ``max_seq_length``); dataset/length/packing fields live on the *config*, not the Trainer.

    Sensible Anvil defaults (override any of them via ``**overrides``):
      * ``max_length=1024`` — tool schemas + a call fit comfortably
      * ``completion_only_loss=True`` — learn the assistant turn, not the prompt
      * ``learning_rate=2e-4`` — typical for adapter training; lower (~2e-5) for full FT
    """
    from trl import SFTConfig

    defaults = dict(
        output_dir=output_dir,
        max_length=1024,
        completion_only_loss=True,
        num_train_epochs=1,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=2,
        learning_rate=2e-4,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        logging_steps=10,
        save_strategy="epoch",
        seed=0,
        report_to=[],
    )
    defaults.update(_precision_kwargs())
    defaults.update(overrides)
    return SFTConfig(**defaults)


def lora_config(r: int = 16, lora_alpha: int = 32, lora_dropout: float = 0.05):
    """LoRA hyperparameters for Anvil (Module 4). Paper: arXiv 2106.09685.

    We freeze the base weights and train two small matrices B·A per adapted layer, so only ~1% of
    the parameters update. Knobs:
      * ``r`` — the rank (capacity of the update). 8-32 is the usual range; 16 is a safe default.
      * ``lora_alpha`` — scaling; the update is multiplied by ``alpha / r`` (=2 here). Bump alpha to
        push the adapter harder, lower it to stay gentle.
      * ``target_modules="all-linear"`` — adapt every linear layer (attention + MLP), the modern
        default that beats hand-picking ``q_proj``/``v_proj``.
    """
    from peft import LoraConfig

    return LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules="all-linear",
        bias="none",
        task_type="CAUSAL_LM",
    )


def _load_unsloth():
    """Load the base via Unsloth's FastLanguageModel (Module 6 — optional accelerator, CUDA only).

    Unsloth is an *optional* accelerator (decision F11): the canonical path stays plain TRL/PEFT.
    Its ``FastLanguageModel`` signature moves between releases, so copy it from a CURRENT official
    Unsloth notebook and pin the version (`unsloth==2026.6.7` here). It is not installed by default
    and needs a CUDA GPU — hence the clear error when it's missing.
    """
    try:
        from unsloth import FastLanguageModel
    except ImportError as exc:
        raise RuntimeError(
            "tier='unsloth' needs the optional accelerator: `pip install "
            "'unsloth==2026.6.7'` (Unsloth, CUDA only). See Module 6."
        ) from exc
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_ID, max_seq_length=2048, load_in_4bit=True, dtype=None)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def unsloth_lora(model, r: int = 16, lora_alpha: int = 32):
    """Apply LoRA the Unsloth way (``FastLanguageModel.get_peft_model``) — not ``peft.get_peft_model``.
    This is the one place the Unsloth path diverges from the plain TRL/PEFT flow."""
    from unsloth import FastLanguageModel

    return FastLanguageModel.get_peft_model(
        model, r=r, lora_alpha=lora_alpha, lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth", random_state=0)


def dpo_args(output_dir: str = "outputs/anvil-dpo", **overrides):
    """DPOConfig for Anvil's preference tuning (Module 8). Paper: arXiv 2305.18290.

    DPO optimizes a preference loss directly — no separate reward model, no online RL loop — which is
    why it replaced RLHF-PPO as the default. Key knob: ``beta`` (how hard to push toward ``chosen``
    and away from ``rejected``; higher = stronger but riskier). Learning rate is much lower than SFT.
    """
    from trl import DPOConfig

    defaults = dict(
        output_dir=output_dir,
        beta=0.1,
        max_length=1024,
        num_train_epochs=1,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=2,
        learning_rate=5e-6,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=10,
        save_strategy="epoch",
        seed=0,
        report_to=[],
    )
    defaults.update(_precision_kwargs())
    defaults.update(overrides)
    return DPOConfig(**defaults)


def grpo_args(output_dir: str = "outputs/anvil-grpo", **overrides):
    """GRPOConfig for Anvil's RL stage (Module 10). Paper: DeepSeekMath, arXiv 2402.03300.

    GRPO is PPO without a value model: sample a *group* of ``num_generations`` completions per
    prompt, reward each, and use the group's mean as the baseline (advantage = reward - group mean).
    Constraint: the effective batch (``per_device_train_batch_size * grad_accum * world_size``) must
    be divisible by ``num_generations``. ``use_vllm`` speeds up rollouts on a GPU; off for CPU/CI.
    """
    from trl import GRPOConfig

    defaults = dict(
        output_dir=output_dir,
        num_generations=4,
        max_completion_length=256,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=2,
        num_train_epochs=1,
        learning_rate=1e-6,
        logging_steps=10,
        save_strategy="epoch",
        seed=0,
        report_to=[],
        use_vllm=False,
    )
    defaults.update(_precision_kwargs())
    defaults.update(overrides)
    return GRPOConfig(**defaults)
