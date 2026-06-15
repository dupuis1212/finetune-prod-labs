"""Anvil's baseline (Module 1): can the *base* model already do the job? No.

We load ``Qwen/Qwen3-4B-Base`` and hand it a few tool-call prompts, then check — qualitatively —
whether it emits anything resembling a structured tool call. It won't: a base model has been
pretrained on raw text and never *taught* to answer with a tool call. That failure is the whole
point — it's the gap the next 14 modules close.

Two deliberate choices for Module 1:
  * We build the prompt by hand (plain string concatenation), NOT with ``apply_chat_template``.
    Templating is Module 2's subject; here we want to feel the naive approach fall over.
  * ``MODEL_ID`` is inline. The frozen model/tokenizer factory (``get_model_and_tokenizer``) is born
    in Module 3 (config.py) — Module 1 freezes nothing.

Run it: ``uv run --env-file .env python -m anvil.baseline``
"""
from __future__ import annotations

import json

MODEL_ID = "Qwen/Qwen3-4B-Base"            # Apache-2.0, base (not -Instruct): we teach the behavior
FALLBACK_MODEL_ID = "HuggingFaceTB/SmolLM3-3B"  # Apache-2.0 alternative if Qwen3 is unavailable

# A few tool-call tasks: a user request plus the tools that are available for it.
BASELINE_EXAMPLES: list[dict] = [
    {
        "query": "What's the weather in Paris right now?",
        "tools": [{"type": "function", "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {"type": "object",
                           "properties": {"city": {"type": "string"}}, "required": ["city"]}}}],
    },
    {
        "query": "Convert 100 US dollars to euros.",
        "tools": [{"type": "function", "function": {
            "name": "convert_currency",
            "description": "Convert an amount from one currency to another.",
            "parameters": {"type": "object",
                           "properties": {"amount": {"type": "number"},
                                          "from": {"type": "string"}, "to": {"type": "string"}},
                           "required": ["amount", "from", "to"]}}}],
    },
    {
        "query": "Search my notes for the phrase 'quarterly review'.",
        "tools": [{"type": "function", "function": {
            "name": "search_notes",
            "description": "Full-text search over the user's notes.",
            "parameters": {"type": "object",
                           "properties": {"query": {"type": "string"}}, "required": ["query"]}}}],
    },
]


def load_base_model(model_id: str = MODEL_ID, *, local_files_only: bool = False):
    """Load (model, tokenizer) for the base model. Reads HF_TOKEN from the environment if set.

    ``model_id`` can also be a local path (used by the offline smoke test with the tiny fixture).
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=local_files_only)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.float32, local_files_only=local_files_only)
    model.eval()
    return model, tokenizer


def build_naive_prompt(example: dict) -> str:
    """A hand-rolled prompt — exactly what you'd try before you know about chat templates (M2)."""
    tools_json = json.dumps(example["tools"])
    return (
        "You have access to these tools (JSON schema):\n"
        f"{tools_json}\n\n"
        f"User: {example['query']}\n"
        "Reply with a single tool call as JSON.\n"
        "Assistant:"
    )


def looks_like_tool_call(text: str) -> bool:
    """Qualitative check (Module 1 only): does the output contain a parseable JSON object with a
    ``name`` field, or a ``<tool_call>`` block? The real, frozen metrics arrive in Module 7."""
    if "<tool_call>" in text:
        return True
    # Scan for balanced {...} spans (handles nested objects, which a flat regex can't) and try
    # to parse each as JSON.
    starts = [i for i, ch in enumerate(text) if ch == "{"]
    for start in starts:
        depth = 0
        for end in range(start, len(text)):
            if text[end] == "{":
                depth += 1
            elif text[end] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start:end + 1])
                    except json.JSONDecodeError:
                        break
                    if isinstance(obj, dict) and ("name" in obj or "function" in obj):
                        return True
                    break
    return False


def run_baseline(model, tokenizer, examples: list[dict] | None = None,
                 max_new_tokens: int = 64) -> list[dict]:
    """Run each example through the model and judge the output qualitatively."""
    import torch

    examples = examples if examples is not None else BASELINE_EXAMPLES
    results = []
    for ex in examples:
        prompt = build_naive_prompt(ex)
        inputs = tokenizer(prompt, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                  pad_token_id=tokenizer.pad_token_id)
        generated = out[0][inputs["input_ids"].shape[1]:]
        raw = tokenizer.decode(generated, skip_special_tokens=True)
        results.append({"query": ex["query"], "raw_output": raw,
                        "tool_call_parseable": looks_like_tool_call(raw)})
    return results


def summarize(results: list[dict]) -> str:
    n_ok = sum(r["tool_call_parseable"] for r in results)
    return (f"base model produced {n_ok}/{len(results)} valid tool calls "
            "— this is the gap the course closes")


def main() -> None:
    try:
        model, tokenizer = load_base_model(MODEL_ID)
    except Exception as exc:  # network/model issues -> tell the reader how to proceed
        print(f"Could not load {MODEL_ID} ({exc}).\n"
              f"Set HF_TOKEN in .env, or try the fallback {FALLBACK_MODEL_ID}.")
        return
    results = run_baseline(model, tokenizer)
    for r in results:
        print(f"\nQ: {r['query']}")
        print(f"  raw: {r['raw_output'][:200]!r}")
        print(f"  tool_call_parseable: {r['tool_call_parseable']}")
    print("\n" + summarize(results))


if __name__ == "__main__":
    main()
