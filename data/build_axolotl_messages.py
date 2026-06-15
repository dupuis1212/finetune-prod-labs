"""Export Anvil's data in the conversational ``messages`` shape Axolotl's ``chat_template`` loader wants.

Anvil's on-disk fixture (anvil_train.jsonl / anvil_eval.jsonl) stores a compact ``query`` + ``tool_calls``
schema (see build_data.py). The bare TRL/PEFT path turns that into ``{messages, tools}`` *in memory* via
``anvil.data.row_to_messages``. Axolotl, by contrast, reads the conversation straight from disk, so the
``field_messages: messages`` recipe (configs/anvil-qlora.yml) needs a file that already carries a
``messages`` column. This script writes that file by reusing the SAME ``row_to_messages`` transform — so
the Axolotl run and the TRL run train on byte-identical conversations, not two drifting copies.

Run from the repo root (with a module's ``anvil`` package importable, e.g. ``module-06`` on the path):
    PYTHONPATH=module-06 python data/build_axolotl_messages.py
writes data/anvil_messages_train.jsonl / data/anvil_messages_eval.jsonl (committed, ready for Axolotl).
"""
from __future__ import annotations
import json
import pathlib

from anvil.data import load_rows, row_to_messages

HERE = pathlib.Path(__file__).resolve().parent


def main() -> None:
    for split, name in [("train", "anvil_messages_train.jsonl"), ("eval", "anvil_messages_eval.jsonl")]:
        rows = [row_to_messages(r) for r in load_rows(split)]
        path = HERE / name
        with path.open("w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"wrote {path.name}: {len(rows)} rows")


if __name__ == "__main__":
    main()
