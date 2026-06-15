"""Anvil's data layer (Module 2): curation + chat templates.

The hard truth of fine-tuning is *data is the model*. This module turns the raw
``argilla/Synth-APIGen-v0.1`` subsample (``data/*.jsonl``, see data/README.md) into conversational
examples and formats them with the model's **chat template** — never by hand.

Frozen schema (06-FIL-ROUGE-SPEC §2). On disk, one JSON object per line:
    {"query": str, "tools": [<OpenAI tool schema>],
     "tool_calls": [{"name": str, "arguments": {...}}] | null,  # null => negative (no call)
     "negative_reason": "no_tools"|"unanswerable"|null, "source_model": str}

In memory, each example is ``{"messages": [...], "tools": [...]}``. The assistant target is either a
tool call (positives) or a short final answer (negatives — *when NOT to call a tool*). TRL applies the
chat template during training because the data is conversational and carries a ``tools`` column; we
also expose ``format_example`` so you can SEE the rendered prompt (the point of this module).
"""
from __future__ import annotations

import json
import pathlib

from datasets import Dataset

# Negatives' assistant target: a short, honest refusal (teaches "answer, don't hallucinate a call").
NEGATIVE_REPLIES = {
    "no_tools": "I don't have a tool that can do that, so I can't complete this request.",
    "unanswerable": "I can't answer this with the tools available.",
}


def _find_data_dir() -> pathlib.Path:
    """Locate the repo-root ``data/`` dir (shared across modules) by walking up from this file."""
    here = pathlib.Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "data" / "anvil_train.jsonl"
        if candidate.exists():
            return parent / "data"
    raise FileNotFoundError("Could not locate data/anvil_train.jsonl from " + str(here))


DATA_DIR = _find_data_dir()
SPLIT_FILES = {"train": "anvil_train.jsonl", "eval": "anvil_eval.jsonl"}


def load_rows(split: str = "train", *, limit: int | None = None) -> list[dict]:
    """Read the raw on-disk rows for a split."""
    path = DATA_DIR / SPLIT_FILES[split]
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return rows[:limit] if limit else rows


def row_to_messages(row: dict) -> dict:
    """Turn one on-disk row into a conversational ``{messages, tools}`` example.

    Positive  -> assistant message whose ``tool_calls`` is the gold call.
    Negative  -> assistant message whose ``content`` is a short refusal (no tool call).
    """
    user = {"role": "user", "content": row["query"]}
    if row["tool_calls"]:
        assistant = {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"type": "function",
                            "function": {"name": tc["name"], "arguments": tc["arguments"]}}
                           for tc in row["tool_calls"]],
        }
    else:
        reply = NEGATIVE_REPLIES.get(row.get("negative_reason"), NEGATIVE_REPLIES["unanswerable"])
        assistant = {"role": "assistant", "content": reply}
    return {"messages": [user, assistant], "tools": row["tools"]}


def load_anvil_dataset(split: str = "train", *, limit: int | None = None) -> Dataset:
    """Load a split as a 🤗 ``Dataset`` with ``messages`` + ``tools`` columns (ready for SFTTrainer)."""
    rows = [row_to_messages(r) for r in load_rows(split, limit=limit)]
    return Dataset.from_list(rows)


def format_example(example: dict, tokenizer, *, add_generation_prompt: bool = False) -> str:
    """Render a ``{messages, tools}`` example through the chat template — the ONE right way.

    Never hand-roll the special tokens: ``apply_chat_template`` knows where ``<|im_start|>``,
    the ``<tools>`` block, and ``<tool_call>`` go for this model. Set ``add_generation_prompt=True``
    to get just the prompt (drop the assistant turn) for generation/eval.
    """
    messages = example["messages"]
    if add_generation_prompt:
        messages = [m for m in messages if m["role"] != "assistant"]
    return tokenizer.apply_chat_template(
        messages, tools=example.get("tools"), tokenize=False,
        add_generation_prompt=add_generation_prompt)


def render_prompt(row: dict, tokenizer) -> str:
    """The prompt half only (user + tools + generation prompt) — what you feed the model at eval."""
    return format_example(row_to_messages(row), tokenizer, add_generation_prompt=True)


def describe_split(split: str = "train") -> dict:
    """Quick stats for a split (used in the lab to inspect the data before training)."""
    rows = load_rows(split)
    n_pos = sum(1 for r in rows if r["tool_calls"])
    return {"split": split, "n": len(rows), "positive": n_pos, "negative": len(rows) - n_pos}


# --- training-ready format (Module 3+): prompt/completion string columns -----------------
# We don't feed the trainer raw nested messages/tools: real tool schemas are heterogeneous, and
# Arrow can't infer one struct type across them. Instead we render each example with the chat
# template into two STRING columns — `prompt` (user + tools + generation prompt) and `completion`
# (the assistant turn). This is Arrow-safe AND lets `completion_only_loss=True` mask the prompt so
# Anvil learns the *answer*, not how to echo the tool schemas back.

def to_prompt_completion(row: dict, tokenizer) -> dict:
    """Render one on-disk row into ``{"prompt": str, "completion": str}`` via the chat template."""
    example = row_to_messages(row)
    prompt = format_example(example, tokenizer, add_generation_prompt=True)
    full = format_example(example, tokenizer, add_generation_prompt=False)
    completion = full[len(prompt):] if full.startswith(prompt) else full
    return {"prompt": prompt, "completion": completion}


def load_sft_dataset(split: str, tokenizer, *, limit: int | None = None) -> Dataset:
    """Load a split as a prompt/completion ``Dataset`` ready for ``SFTTrainer`` (string columns)."""
    rows = load_rows(split, limit=limit)
    return Dataset.from_list([to_prompt_completion(r, tokenizer) for r in rows])


# --- preference data (Module 8, DPO): (prompt, chosen, rejected) triples -----------------
# Anvil already produces good calls after SFT; DPO sharpens it by contrast. We don't need a human
# labelling team — we synthesize a "rejected" by degrading the gold call three ways in rotation:
# a wrong tool name, dropped arguments, or chatty prose instead of a call. The gold render is
# "chosen". This teaches Anvil to *prefer* the precise call over plausible-looking failures.

def _wrong_name(tool_calls: list[dict]) -> list[dict]:
    return [{"name": tc["name"] + "_v2", "arguments": tc["arguments"]} for tc in tool_calls]


def _drop_args(tool_calls: list[dict]) -> list[dict]:
    return [{"name": tc["name"], "arguments": {}} for tc in tool_calls]


_PROSE_REJECT = " Sure! I can help with that — let me know if you'd like anything else."


def make_preference_pairs(split: str, tokenizer, *, limit: int | None = None) -> list[dict]:
    """Build ``{prompt, chosen, rejected}`` triples from the positive rows of a split."""
    rows = [r for r in load_rows(split, limit=limit) if r["tool_calls"]]
    pairs = []
    for i, row in enumerate(rows):
        prompt = render_prompt(row, tokenizer)
        chosen = to_prompt_completion(row, tokenizer)["completion"]
        strategy = i % 3
        if strategy == 2:
            rejected = _PROSE_REJECT
        else:
            degrade = _wrong_name if strategy == 0 else _drop_args
            bad = {**row, "tool_calls": degrade(row["tool_calls"])}
            rejected = to_prompt_completion(bad, tokenizer)["completion"]
        if rejected != chosen:
            pairs.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})
    return pairs


def make_preference_dataset(split: str, tokenizer, *, limit: int | None = None) -> Dataset:
    """Preference triples as a ``Dataset`` ready for ``DPOTrainer``/ORPO/SimPO (string columns)."""
    return Dataset.from_list(make_preference_pairs(split, tokenizer, limit=limit))


def make_kto_dataset(split: str, tokenizer, *, limit: int | None = None) -> Dataset:
    """KTO wants *unpaired binary* data: ``{prompt, completion, label}`` (Module 9).

    We split each preference pair into two rows — the chosen completion labelled ``True`` (desirable)
    and the rejected one ``False`` (undesirable). KTO needs only this thumbs-up/down signal, which is
    far cheaper to collect at scale than full pairwise rankings.
    """
    pairs = make_preference_pairs(split, tokenizer, limit=limit)
    rows = []
    for p in pairs:
        rows.append({"prompt": p["prompt"], "completion": p["chosen"], "label": True})
        rows.append({"prompt": p["prompt"], "completion": p["rejected"], "label": False})
    return Dataset.from_list(rows)


def make_grpo_dataset(split: str, tokenizer, *, limit: int | None = None) -> Dataset:
    """GRPO data (Module 10): just ``{prompt, gold}``. The model generates completions; a verifiable
    reward grades them against ``gold`` (the expected tool calls, JSON-encoded so Arrow stays happy).
    No "chosen"/"rejected" — the reward function IS the supervision (RLVR)."""
    rows = load_rows(split, limit=limit)
    return Dataset.from_list([
        {"prompt": render_prompt(r, tokenizer), "gold": json.dumps(r["tool_calls"] or [])}
        for r in rows
    ])


def main() -> None:
    """`python -m anvil.data` — inspect the splits and one chat-templated example."""
    from transformers import AutoTokenizer

    for split in ("train", "eval"):
        print(f"{split}: {describe_split(split)}")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Base")
    example = row_to_messages(load_rows("train", limit=1)[0])
    rendered = format_example(example, tokenizer)
    print("\n--- one chat-templated example ---")
    print(rendered)
    n = len(tokenizer(rendered)["input_ids"])
    print(f"\ntokens: {n} | eos: {tokenizer.eos_token} {tokenizer.eos_token_id}")


if __name__ == "__main__":
    main()
