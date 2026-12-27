"""Eyeball what Patram actually said, and what we parsed out of it.

Run this straight after the smoke run and BEFORE the full sweep. If the parsers
are misreading Patram's reply format, this is where you see it — and fixing it
now costs five minutes instead of a whole cached sweep.

    python inspect_replies.py                 # from the cache
    python inspect_replies.py --n 8
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.signals import (FIELDS, MONEY_FIELDS, abstention_score, extract_json,
                         _single_value, norm_field)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--n", type=int, default=6)
    a = ap.parse_args()

    files = sorted(a.cache.glob("*.json"))
    if not files:
        print(f"no cached calls in {a.cache}/ — run the smoke test first:\n"
              f"  python eval.py --run --corpus data/smoke --profile fast")
        return 1

    print(f"{len(files)} cached calls in {a.cache}/\n")
    by_kind: dict[str, list] = {}
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        p = d["prompt"]
        kind = ("extract" if p.startswith("Extract the vendor")
                else "forensic" if "Transcribe ALL" in p
                else "plain_ocr" if p.startswith("give me ocr")
                else "targeted" if p.startswith("Only the")
                else "field_q")
        by_kind.setdefault(kind, []).append(d)

    for kind, items in by_kind.items():
        print("=" * 76)
        print(f"{kind.upper()}  ({len(items)} calls)")
        print("=" * 76)
        for d in items[:a.n]:
            print(f"\nPROMPT  {d['prompt'][:90]}")
            ans = d["answer"]
            print(f"REPLY   {ans[:400]}{' …' if len(ans) > 400 else ''}")
            if kind == "extract":
                j = extract_json(ans)
                print(f"PARSED  { 'OK' if j else '*** EMPTY — parser failed ***'}  "
                      f"keys={sorted(j)[:9]}")
                missing = [f for f in FIELDS if f not in j]
                if missing:
                    print(f"        missing keys: {missing}")
            elif kind in ("targeted", "field_q"):
                guesses = {f: _single_value(f, ans) for f in FIELDS
                           if f.replace('_', ' ') in d["prompt"].lower()
                           or f in d["prompt"].lower()}
                print(f"PARSED  {guesses}")
                print(f"ABSTAIN {abstention_score(ans)}")
            print("-" * 76)

    print("\nCHECK THESE:")
    print("  1. Does EXTRACT parse to a dict with all 7 keys?")
    print("  2. Do TARGETED replies parse to a value, not None?")
    print("  3. Does ABSTAIN fire 1.0 on replies that really are refusals,")
    print("     and 0.0 on normal answers? If not, widen _REFUSAL_PAT in signals.py.")
    print("  4. Are money values recovered from Indian formatting (1,66,829.41)?")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
