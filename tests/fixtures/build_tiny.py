"""Build a tiny, fully-offline Anvil test fixture: a byte-level tokenizer that carries the
REAL Qwen3 tool-calling chat template + a tiny random Qwen3 model.

Why this exists (06-FIL-ROUGE-SPEC §2): every module's smoke_test.py must run with NO GPU and
NO network, deterministically. Real fine-tuning needs a real (tiny) model, so we ship one in the
repo instead of downloading at test time. The tokenizer is byte-level (vocab ~270) so the fixture
stays under 1 MB, yet it carries Qwen3's exact `apply_chat_template(messages, tools=...)` Jinja
(copied verbatim from Qwen/Qwen3-4B-Base) — so the data/eval template logic is tested against the
SAME tool-call format Anvil learns in production: `<tool_call>\n{...}\n</tool_call>`.

Reproducible: `python tests/fixtures/build_tiny.py`. The template file lives beside this script.
"""
from __future__ import annotations
import pathlib

import torch
from tokenizers import Tokenizer, models, pre_tokenizers, decoders
from transformers import PreTrainedTokenizerFast, AutoModelForCausalLM, Qwen3Config

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "tiny-qwen3"
TEMPLATE = (HERE / "qwen3_chat_template.jinja").read_text()

SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>",
            "<tool_call>", "</tool_call>", "<think>", "</think>"]


def build_tokenizer() -> PreTrainedTokenizerFast:
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    vocab = {ch: i for i, ch in enumerate(sorted(alphabet))}
    for tok in SPECIALS:
        vocab[tok] = len(vocab)
    tk = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tk,
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        additional_special_tokens=["<|im_start|>", "<tool_call>", "</tool_call>", "<think>", "</think>"],
    )
    fast.chat_template = TEMPLATE
    return fast


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tok = build_tokenizer()
    tok.save_pretrained(OUT)
    cfg = Qwen3Config(
        vocab_size=tok.vocab_size, hidden_size=16, intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
        max_position_embeddings=1024, tie_word_embeddings=True,
        eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"),
        pad_token_id=tok.convert_tokens_to_ids("<|endoftext|>"),
    )
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg)
    model.save_pretrained(OUT)
    print(f"wrote fixture to {OUT} (vocab={tok.vocab_size}, params={model.num_parameters()})")


if __name__ == "__main__":
    main()
