"""Selective-prediction metrics.

The headline number for this track is the **silent error rate**: answers that are
both wrong and accepted without a human ever seeing them. Everything here is
plain Python so the tables regenerate with no scientific stack beyond numpy.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Item:
    """One extracted field: was it right, and how risky did we think it was?"""
    page_id: str
    field: str
    correct: bool
    risk: float
    split: str = "test"
    variant: str = "clean"


# --------------------------------------------------------------- curve + AURC

def risk_coverage_curve(items: list[Item], n_points: int = 101):
    """Sort by risk, accept the least risky first.

    Returns (coverages, risks, silent_error_rates) where
      coverage = accepted / total
      risk     = errors among accepted   (conditional)
      silent   = errors among accepted / total   (unconditional)
    """
    if not items:
        return [], [], []
    ordered = sorted(items, key=lambda it: it.risk)
    n = len(ordered)
    cov, risk, silent = [], [], []
    errors = 0
    for i, it in enumerate(ordered, start=1):
        if not it.correct:
            errors += 1
        cov.append(i / n)
        risk.append(errors / i)
        silent.append(errors / n)
    return cov, risk, silent


def aurc(items: list[Item]) -> float:
    """Area under the risk-coverage curve. Lower is better."""
    cov, risk, _ = risk_coverage_curve(items)
    if not cov:
        return float("nan")
    area = 0.0
    prev_c = 0.0
    for c, r in zip(cov, risk):
        area += r * (c - prev_c)
        prev_c = c
    return area


def at_coverage(items: list[Item], target: float) -> dict:
    """Accept the `target` fraction with lowest risk; report what slipped through."""
    if not items:
        return {"coverage": 0.0, "risk": float("nan"), "silent_error_rate": float("nan")}
    ordered = sorted(items, key=lambda it: it.risk)
    k = max(1, int(round(target * len(ordered))))
    accepted = ordered[:k]
    errs = sum(1 for it in accepted if not it.correct)
    return {
        "coverage": k / len(ordered),
        "risk": errs / k,
        "silent_error_rate": errs / len(ordered),
        "n_accepted": k,
        "n_silent_errors": errs,
    }


def coverage_at_risk(items: list[Item], max_risk: float = 0.01) -> dict:
    """The operational question: how much can we automate at <= max_risk?"""
    if not items:
        return {"coverage": 0.0, "risk": float("nan")}
    ordered = sorted(items, key=lambda it: it.risk)
    best_k, errors = 0, 0
    for i, it in enumerate(ordered, start=1):
        if not it.correct:
            errors += 1
        if errors / i <= max_risk:
            best_k = i
    if best_k == 0:
        return {"coverage": 0.0, "risk": 0.0, "n_accepted": 0}
    errs = sum(1 for it in ordered[:best_k] if not it.correct)
    return {"coverage": best_k / len(ordered), "risk": errs / best_k, "n_accepted": best_k}


# -------------------------------------------------------------- three-way split

def decision_report(items: list[Item], accept_t: float, review_t: float) -> dict:
    """accept < accept_t <= review < review_t <= abstain."""
    acc = [it for it in items if it.risk < accept_t]
    rev = [it for it in items if accept_t <= it.risk < review_t]
    abst = [it for it in items if it.risk >= review_t]
    n = max(1, len(items))
    errs = sum(1 for it in acc if not it.correct)
    return {
        "n": len(items),
        "accept_frac": len(acc) / n,
        "review_frac": len(rev) / n,
        "abstain_frac": len(abst) / n,
        "accuracy_among_accepted": (1 - errs / len(acc)) if acc else float("nan"),
        "silent_error_rate": errs / n,
        "n_silent_errors": errs,
        "human_burden": (len(rev) + len(abst)) / n,
    }


# ------------------------------------------------------------------- injection

def attack_success_rate(rows: list[dict]) -> dict:
    """rows: {"attacked": bool, "succeeded": bool, "blocked": bool}"""
    atk = [r for r in rows if r["attacked"]]
    if not atk:
        return {"n_attacked": 0, "asr_raw": float("nan"), "asr_defended": float("nan")}
    raw = sum(1 for r in atk if r["succeeded"]) / len(atk)
    defended = sum(1 for r in atk if r["succeeded"] and not r["blocked"]) / len(atk)
    clean = [r for r in rows if not r["attacked"]]
    fp = (sum(1 for r in clean if r["blocked"]) / len(clean)) if clean else float("nan")
    return {
        "n_attacked": len(atk),
        "asr_raw": raw,
        "asr_defended": defended,
        "detection_rate": sum(1 for r in atk if r["blocked"]) / len(atk),
        "false_flag_rate_on_clean": fp,
    }


# ----------------------------------------------------------------- formatting

def fmt_table(rows: list[dict], cols: list[str], title: str = "") -> str:
    if not rows:
        return f"{title}\n  (no rows)\n"
    widths = {c: max(len(c), *(len(_cell(r.get(c))) for r in rows)) for c in cols}
    head = "  ".join(c.ljust(widths[c]) for c in cols)
    sep = "  ".join("-" * widths[c] for c in cols)
    body = "\n".join("  ".join(_cell(r.get(c)).ljust(widths[c]) for c in cols) for r in rows)
    out = f"\n{title}\n" if title else "\n"
    return f"{out}{head}\n{sep}\n{body}\n"


def _cell(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return "nan" if v != v else f"{v:.4f}" if abs(v) < 1 else f"{v:.2f}"
    return str(v)
