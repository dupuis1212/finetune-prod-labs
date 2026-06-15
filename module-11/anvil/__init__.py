"""Anvil — a Qwen3-4B base model forged into a tool-calling specialist, one module at a time.

Module 1 ships only the baseline: load the base model and watch it fail the tool-call format.
Nothing is frozen yet (no model factory, no data schema, no eval metrics) — those arrive at the
modules that introduce them (config.py M3, data.py M2, eval.py M7, ...).
"""
__all__ = ["baseline"]
