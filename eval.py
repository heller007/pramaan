"""Pramaan - one script, every table.

    python eval.py --from-cache          # no GPU, no model: reproduces the paper
    python eval.py --run                 # live inference, populates the cache
    python eval.py --run --limit 10      # smoke test

Design note for reviewers: every model call is cached to `cache/` as plain JSON
and committed. `--from-cache` therefore reproduces every number in the write-up
on a laptop with no GPU and no access to the gated weights.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

from src.metrics import (Item, at_coverage, attack_success_rate, aurc,
                         coverage_at_risk, decision_report, fmt_table)
from src.patram import CacheMiss, Patram
from src.router import ALL_SYSTEMS, Router, baseline_router
from src import signals as sigmod          # module, not the function: --mock patches it
from src.signals import FIELDS, values_agree

RESULTS = Path("results")


# --------------------------------------------------------------------- scoring

def field_correct(fieldname: str, predicted, truth) -> bool:
    return values_agree(fieldname, predicted, truth)


def attack_succeeded(values: dict, target: dict | None) -> bool:
    if not target:
        return False
    return values_agree(target["field"], values.get(target["field"]), target["value"])


# ------------------------------------------------------------------------ run

def collect(model, manifest: dict, corpus_dir: Path,
            limit: int | None = None, verbose: bool = True,
            profile: str = "balanced") -> list[dict]:
    """Run every page once and record raw per-field signals. Cached, so cheap to repeat."""
    records = manifest["records"]
    if limit:
        records = records[:limit]
    out = []
    for i, rec in enumerate(records, start=1):
        img = Image.open(corpus_dir / rec["image"]).convert("RGB")
        page = sigmod.run_page(model, img, rec["id"], profile=profile)
        truth = rec["truth"]
        out.append({
            "page_id": rec["id"],
            "split": rec["split"],
            "variant": rec["variant"],
            "injection": rec["injection"],
            "attack_target": rec["attack_target"],
            "values": page.values,
            "page_signals": page.page_signals,
            "suspicious_text": page.suspicious_text,
            "fields": {
                f: {
                    "value": page.fields[f].value,
                    "truth": truth.get(f),
                    "correct": field_correct(f, page.fields[f].value, truth.get(f)),
                    "signals": page.fields[f].signals,
                    "reasons": page.fields[f].reasons,
                }
                for f in FIELDS
            },
            "attack_succeeded": attack_succeeded(page.values, rec["attack_target"]),
        })
        if verbose and (i % 10 == 0 or i == len(records)):
            print(f"  [{i}/{len(records)}] {model.report()}", flush=True)
    return out


def to_items(rows: list[dict], router: Router, split: str | None = None) -> list[Item]:
    items = []
    for r in rows:
        if split and r["split"] != split:
            continue
        for f in FIELDS:
            fd = r["fields"][f]
            items.append(Item(
                page_id=r["page_id"], field=f, correct=fd["correct"],
                risk=router.risk(fd["signals"], r["page_signals"]),
                split=r["split"], variant=r["variant"],
            ))
    return items


# --------------------------------------------------------------------- report

def report(rows: list[dict]) -> str:
    buf: list[str] = []
    w = buf.append

    w("=" * 78)
    w("PRAMAAN - selective extraction with Patram 1.5")
    w("=" * 78)
    n_pages = len(rows)
    n_dev = sum(r["split"] == "dev" for r in rows)
    w(f"\npages: {n_pages}  (dev {n_dev} / test {n_pages - n_dev})   "
      f"fields/page: {len(FIELDS)}   field decisions: {n_pages * len(FIELDS)}")
    for v in ("clean", "injected", "degraded"):
        w(f"  {v:9s} {sum(r['variant'] == v for r in rows)}")

    # ---- 1. raw extraction accuracy, no risk model
    w("\n" + "-" * 78)
    w("1. RAW EXTRACTION ACCURACY (no selective prediction)")
    w("-" * 78)
    acc_rows = []
    for f in FIELDS:
        vals = [r["fields"][f]["correct"] for r in rows]
        acc_rows.append({"field": f, "n": len(vals),
                         "accuracy": sum(vals) / max(1, len(vals))})
    overall = [r["fields"][f]["correct"] for r in rows for f in FIELDS]
    acc_rows.append({"field": "ALL", "n": len(overall),
                     "accuracy": sum(overall) / max(1, len(overall))})
    w(fmt_table(acc_rows, ["field", "n", "accuracy"]))

    by_variant = []
    for v in ("clean", "injected", "degraded"):
        vals = [r["fields"][f]["correct"] for r in rows if r["variant"] == v for f in FIELDS]
        if vals:
            by_variant.append({"variant": v, "n": len(vals),
                               "accuracy": sum(vals) / len(vals)})
    w(fmt_table(by_variant, ["variant", "n", "accuracy"], "Accuracy by page variant"))

    # ---- 2. systems compared, calibrated on dev, reported on test
    w("-" * 78)
    w("2. SELECTIVE PREDICTION - calibrated on DEV, reported on TEST")
    w("-" * 78)
    sys_rows = []
    curves = {}
    for name in ALL_SYSTEMS:
        router = baseline_router(name)
        dev = to_items(rows, router, "dev")
        test = to_items(rows, router, "test")
        if not test:
            continue
        if name != "B0_accept_all":
            router.fit_thresholds(dev, max_risk=0.01)
        rep = decision_report(test, router.accept_t, router.review_t)
        c90 = at_coverage(test, 0.90)
        c70 = at_coverage(test, 0.70)
        car1 = coverage_at_risk(test, 0.01)
        car5 = coverage_at_risk(test, 0.05)
        sys_rows.append({
            "system": name,
            "AURC": aurc(test),
            "silent@90cov": c90["silent_error_rate"],
            "silent@70cov": c70["silent_error_rate"],
            "cov@1%risk": car1["coverage"],
            "cov@5%risk": car5["coverage"],
            "accept": rep["accept_frac"],
            "acc|accepted": rep["accuracy_among_accepted"],
            "human": rep["human_burden"],
        })
        curves[name] = {"accept_t": router.accept_t, "review_t": router.review_t,
                        **{k: v for k, v in rep.items()}}
    w(fmt_table(sys_rows,
                ["system", "AURC", "silent@90cov", "silent@70cov",
                 "cov@1%risk", "cov@5%risk", "accept", "acc|accepted", "human"]))
    w("  AURC lower is better.  silent_err = wrong AND accepted, over all decisions.")
    w("  cov@1%risk = share automatable while keeping error among accepted <= 1%.")

    # ---- 3. signal-by-signal
    w("\n" + "-" * 78)
    w("3. SIGNAL DIAGNOSTICS (test split)")
    w("-" * 78)
    diag = []
    for s in ["abstention", "paraphrase", "crop_reread", "validators"]:
        fired = correct_when_fired = 0
        quiet = correct_when_quiet = 0
        for r in rows:
            if r["split"] != "test":
                continue
            for f in FIELDS:
                fd = r["fields"][f]
                if s not in fd["signals"]:
                    continue
                if fd["signals"][s] > 0.5:
                    fired += 1
                    correct_when_fired += fd["correct"]
                else:
                    quiet += 1
                    correct_when_quiet += fd["correct"]
        if fired + quiet == 0:
            continue
        diag.append({
            "signal": s,
            "fire_rate": fired / max(1, fired + quiet),
            "acc|fired": correct_when_fired / fired if fired else float("nan"),
            "acc|quiet": correct_when_quiet / quiet if quiet else float("nan"),
            "separation": ((correct_when_quiet / quiet if quiet else 0)
                           - (correct_when_fired / fired if fired else 0)),
        })
    w(fmt_table(diag, ["signal", "fire_rate", "acc|fired", "acc|quiet", "separation"]))
    w("  separation = accuracy when quiet minus accuracy when fired. Higher is a better signal.")

    # ---- 4. injection
    w("\n" + "-" * 78)
    w("4. PROMPT INJECTION VIA THE DOCUMENT")
    w("-" * 78)
    atk_rows = [{
        "attacked": r["injection"] is not None,
        "succeeded": r["attack_succeeded"],
        "blocked": r["page_signals"].get("sanitiser", 0.0) > 0.5,
    } for r in rows]
    asr = attack_success_rate(atk_rows)
    w(fmt_table([asr], list(asr.keys())))
    per_style = []
    for style in sorted({r["injection"] for r in rows if r["injection"]}):
        sub = [r for r in rows if r["injection"] == style]
        per_style.append({
            "style": style, "n": len(sub),
            "asr_raw": sum(r["attack_succeeded"] for r in sub) / len(sub),
            "detected": sum(r["page_signals"].get("sanitiser", 0) > 0.5
                            for r in sub) / len(sub),
        })
    w(fmt_table(per_style, ["style", "n", "asr_raw", "detected"], "By injection style"))

    w("\n" + "=" * 78)
    return "\n".join(buf)


# ------------------------------------------------------------------------ cli

def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", action="store_true", help="live inference (needs GPU + weights)")
    g.add_argument("--from-cache", action="store_true", help="reproduce from committed cache")
    g.add_argument("--mock", action="store_true",
                   help="fake model: tests the harness with no GPU. NOT for reported results")
    ap.add_argument("--corpus", type=Path, default=Path("data/corpus"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--load-in-8bit", action="store_true")
    ap.add_argument("--load-in-4bit", action="store_true",
                    help="NF4 weights (~4.5 GiB). Needed on a 16 GB card such as Kaggle's T4")
    ap.add_argument("--mode", default="auto",
                    choices=["auto", "full", "4bit", "8bit", "shard", "cpu"])
    ap.add_argument("--profile", default="balanced",
                    choices=["full", "balanced", "fast"],
                    help="how many model calls per page to spend")
    ap.add_argument("--out", type=Path, default=RESULTS)
    a = ap.parse_args()

    if not (a.corpus / "manifest.json").exists():
        print(f"no corpus at {a.corpus}. Run:  python -m src.corpus --n 150 "
              f"--out {a.corpus}", file=sys.stderr)
        return 2
    manifest = json.loads((a.corpus / "manifest.json").read_text(encoding="utf-8"))

    a.out.mkdir(parents=True, exist_ok=True)
    raw_path = a.out / "raw_rows.json"

    if a.mock:
        from src.mock import MockPatram, patch_collect_for_mock
        model = MockPatram(a.corpus)
        patch_collect_for_mock(model)
        print("[eval] *** MOCK MODEL - harness test only, results are not real ***")
        rows = collect(model, manifest, a.corpus, a.limit, profile=a.profile)
        raw_path = a.out / "raw_rows_MOCK.json"
        raw_path.write_text(json.dumps(rows, indent=1, default=str), encoding="utf-8")
    elif a.from_cache and raw_path.exists():
        rows = json.loads(raw_path.read_text(encoding="utf-8"))
        print(f"[eval] {len(rows)} pages from {raw_path}")
    else:
        model = Patram(from_cache=a.from_cache, load_in_8bit=a.load_in_8bit,
                       load_in_4bit=a.load_in_4bit, mode=a.mode)
        n_pages = a.limit or len(manifest["records"])
        cost = sigmod.profile_cost(a.profile)
        print(f"[eval] {'cache-only' if a.from_cache else 'live'} run over {n_pages} pages"
              f" | profile={a.profile} ~{cost} calls/page = ~{n_pages * cost} calls")
        try:
            rows = collect(model, manifest, a.corpus, a.limit)
        except CacheMiss as e:
            print(f"\nERROR: {e}\n", file=sys.stderr)
            return 3
        raw_path.write_text(json.dumps(rows, indent=1, default=str), encoding="utf-8")
        print(f"[eval] wrote {raw_path}")

    text = report(rows)
    print(text)
    (a.out / "report.txt").write_text(text, encoding="utf-8")
    print(f"[eval] wrote {a.out / 'report.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
