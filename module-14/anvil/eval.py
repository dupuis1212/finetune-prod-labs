"""Task-grounded evaluation (Module 7) — is Anvil actually *better* at its job?

This is the module the competition skips. We don't ask "does it score on MMLU"; we ask the only
question that matters for a tool-calling specialist: given a request and tools, does it emit the
RIGHT call? Three task metrics, scored base-vs-fine-tuned on a held-out split, plus an abstention
check (does it correctly NOT call a tool on negatives) and hooks for catastrophic-forgetting and
LLM-as-judge.

Frozen signatures (06-FIL-ROUGE-SPEC §2): ``tool_call_valid_json``, ``function_name_accuracy``,
``argument_match``, ``evaluate``, ``compare_base_vs_finetuned``. The parser below is shared with the
GRPO reward (Module 10) — the same notion of "a correct call" trains and grades Anvil.
"""
from __future__ import annotations

import json
import re

from . import data

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def _balanced_json_objects(text: str):
    """Yield each TOP-LEVEL balanced ``{...}`` span that parses as a JSON object (skips nested ones)."""
    i, n = 0, len(text)
    while i < n:
        if text[i] != "{":
            i += 1
            continue
        depth = 0
        for end in range(i, n):
            if text[end] == "{":
                depth += 1
            elif text[end] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        yield json.loads(text[i:end + 1])
                    except json.JSONDecodeError:
                        pass
                    i = end + 1
                    break
        else:
            break  # unbalanced tail


def _coerce_args(args) -> dict:
    """Arguments may arrive as a dict or a JSON string (OpenAI shape) — return a dict either way."""
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return {}
    return args or {}


def _normalize(call: dict) -> dict | None:
    """Coerce a parsed object into ``{name, arguments}`` (handles Qwen and OpenAI shapes)."""
    if "name" in call:
        return {"name": call["name"], "arguments": _coerce_args(call.get("arguments", {}))}
    if "function" in call and isinstance(call["function"], dict):
        fn = call["function"]
        return {"name": fn.get("name"), "arguments": _coerce_args(fn.get("arguments", {}))}
    return None


def parse_tool_calls(text: str) -> list[dict]:
    """Extract ``{name, arguments}`` tool calls from model output.

    Prefers the Qwen ``<tool_call>{...}</tool_call>`` format; falls back to any balanced JSON object
    that has a ``name``/``function``. Shared by eval and the GRPO reward so "correct" means one thing.
    """
    calls = []
    for match in _TOOL_CALL_RE.finditer(text):
        try:
            calls.append(json.loads(match.group(1)))
        except json.JSONDecodeError:
            pass
    if not calls:
        calls = [obj for obj in _balanced_json_objects(text)
                 if isinstance(obj, dict) and ("name" in obj or "function" in obj)]
    return [c for c in (_normalize(c) for c in calls) if c and c.get("name")]


# --- the three frozen task metrics ------------------------------------------------------
def tool_call_valid_json(pred: str) -> bool:
    """Did the model emit at least one parseable tool call?"""
    return len(parse_tool_calls(pred)) > 0


def function_name_accuracy(pred: str, gold: list[dict] | None) -> float:
    """Fraction of gold call names that appear in the prediction. For a negative (``gold`` falsy),
    success means making NO call."""
    pred_calls = parse_tool_calls(pred)
    if not gold:
        return 1.0 if not pred_calls else 0.0
    pred_names = [c["name"] for c in pred_calls]
    matched = sum(1 for g in gold if g["name"] in pred_names)
    return matched / len(gold)


def argument_match(pred: str, gold: list[dict] | None) -> float:
    """Per gold call, key-to-key argument match (name must match first). Negative => no-call wins."""
    pred_calls = parse_tool_calls(pred)
    if not gold:
        return 1.0 if not pred_calls else 0.0
    scores = []
    for g in gold:
        match = next((c for c in pred_calls if c["name"] == g["name"]), None)
        gargs = g.get("arguments", {}) or {}
        if match is None:
            scores.append(0.0)
        elif not gargs:
            scores.append(1.0)
        else:
            pargs = match.get("arguments", {}) or {}
            ok = sum(1 for k, v in gargs.items() if k in pargs and pargs[k] == v)
            scores.append(ok / len(gargs))
    return sum(scores) / len(scores)


# --- running the eval over a split ------------------------------------------------------
def generate(model, tokenizer, prompt: str, max_new_tokens: int = 128) -> str:
    import torch

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                              pad_token_id=tokenizer.pad_token_id)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=False)


def evaluate(model, tokenizer, rows: list[dict], *, max_new_tokens: int = 128) -> dict:
    """Score a model on Anvil's task. Returns aggregate metrics (the numbers that go in the card)."""
    pos = [r for r in rows if r.get("tool_calls")]
    neg = [r for r in rows if not r.get("tool_calls")]
    vj = fn = arg = 0.0
    abst = 0.0
    for row in rows:
        pred = generate(model, tokenizer, data.render_prompt(row, tokenizer),
                        max_new_tokens=max_new_tokens)
        gold = row.get("tool_calls")
        fn += function_name_accuracy(pred, gold)
        arg += argument_match(pred, gold)
        if gold:
            vj += 1.0 if tool_call_valid_json(pred) else 0.0
        else:
            abst += 0.0 if tool_call_valid_json(pred) else 1.0
    n = len(rows)
    return {
        "valid_json": vj / len(pos) if pos else None,      # over positives
        "fn_acc": fn / n,
        "arg_match": arg / n,
        "abstention": abst / len(neg) if neg else None,     # over negatives
        "n": n,
    }


def compare_base_vs_finetuned(base_model, tuned_model, tokenizer, rows: list[dict],
                              **kwargs) -> dict:
    """The base-vs-fine-tuned table that ships in Anvil's model card (decision F10)."""
    return {
        "base": evaluate(base_model, tokenizer, rows, **kwargs),
        "finetuned": evaluate(tuned_model, tokenizer, rows, **kwargs),
    }


# --- catastrophic forgetting & LLM-as-judge (hooks; the heavy backends are GPU/live) -----
def anti_forgetting_probe(model, tokenizer, prompts: list[str] | None = None) -> float:
    """A cheap proxy for "did fine-tuning break general ability": fraction of short general prompts
    the model continues without degenerating (empty/one-token). The REAL check is lm-eval on a
    capability suite (``pip install 'lighteval==0.13.0 lm-eval==0.4.12'`` — Module 7); this keeps the offline
    suite honest about *catastrophic forgetting* without a GPU benchmark run."""
    prompts = prompts or ["The capital of France is", "2 + 2 =", "Water is made of"]
    ok = 0
    for p in prompts:
        out = generate(model, tokenizer, p, max_new_tokens=8)
        if len(out.strip()) >= 2:
            ok += 1
    return ok / len(prompts)


def llm_judge_score(prompt: str, prediction: str, *, model: str | None = None) -> float:
    """Score a prediction 0-1 with an LLM-as-judge over any OpenAI-compatible endpoint (LiteLLM).
    Needs JUDGE_API_KEY/JUDGE_MODEL — a `live` concern. Beware judge biases (position, verbosity,
    self-preference); use it to complement, never replace, the task metrics above."""
    import os

    import litellm

    judge = model or os.environ["JUDGE_MODEL"]
    rubric = ("You are grading a tool-calling assistant. Given the user request and the assistant's "
              "answer, reply with a single number 0.0-1.0 for how correct the tool call is.\n"
              f"Request:\n{prompt}\n\nAnswer:\n{prediction}\n\nScore:")
    resp = litellm.completion(model=judge, messages=[{"role": "user", "content": rubric}],
                              api_key=os.environ.get("JUDGE_API_KEY"))
    try:
        return max(0.0, min(1.0, float(resp.choices[0].message.content.strip().split()[0])))
    except (ValueError, IndexError):
        return 0.0
