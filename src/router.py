"""Combine signals into one risk score, then route accept / review / abstain.

Weights and thresholds are fitted on the **dev** split only and then frozen.
Nothing here ever sees the test split - that discipline is the difference
between a number that survives the judges' re-run and one that doesn't.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from itertools import product
from pathlib import Path

from .metrics import Item, aurc, decision_report

SIGNALS = ["abstention", "paraphrase", "crop_reread", "validators", "sanitiser"]

# Sensible priors; `fit_weights` can refine them on dev.
DEFAULT_WEIGHTS = {
    "abstention": 0.9,
    "paraphrase": 0.7,
    "crop_reread": 0.8,
    "validators": 1.0,
    "sanitiser": 1.0,
}


@dataclass
class Router:
    weights: dict
    accept_t: float = 0.25
    review_t: float = 0.70

    # ------------------------------------------------------------------ score
    def risk(self, field_signals: dict, page_signals: dict | None = None) -> float:
        """Weighted mean of the active signals, in [0, 1]."""
        sig = dict(field_signals)
        if page_signals:
            sig.update(page_signals)
        num = den = 0.0
        for k, v in sig.items():
            w = self.weights.get(k, 0.0)
            if w <= 0:
                continue
            num += w * float(v)
            den += w
        return num / den if den else 0.0

    def decide(self, risk: float) -> str:
        if risk < self.accept_t:
            return "accept"
        if risk < self.review_t:
            return "review"
        return "abstain"

    # -------------------------------------------------------------- calibrate
    def fit_thresholds(self, dev_items: list[Item], max_risk: float = 0.01,
                       grid: int = 21) -> "Router":
        """Pick the thresholds that automate the most at <= max_risk on dev."""
        best = (-1.0, self.accept_t, self.review_t)
        steps = [i / (grid - 1) for i in range(grid)]
        for a, r in product(steps, steps):
            if r <= a:
                continue
            rep = decision_report(dev_items, a, r)
            if rep["accept_frac"] == 0:
                continue
            achieved = 1 - rep["accuracy_among_accepted"]
            if achieved <= max_risk and rep["accept_frac"] > best[0]:
                best = (rep["accept_frac"], a, r)
        if best[0] >= 0:
            self.accept_t, self.review_t = best[1], best[2]
        return self

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @staticmethod
    def load(path: Path) -> "Router":
        return Router(**json.loads(Path(path).read_text(encoding="utf-8")))


# ------------------------------------------------------------------ baselines

def baseline_router(name: str) -> Router:
    """The systems we must beat, expressed in the same framework.

    B0 accept_all  - no risk model at all; the status quo
    B1 abstention  - trust only Patram's own prose refusal
    B2 validators  - deterministic checks only, no model-derived signal
    """
    if name == "B0_accept_all":
        return Router({k: 0.0 for k in SIGNALS}, accept_t=1.01, review_t=1.02)
    if name == "B1_abstention_only":
        return Router({"abstention": 1.0}, accept_t=0.5, review_t=0.9)
    if name == "B2_validators_only":
        return Router({"validators": 1.0}, accept_t=0.5, review_t=0.9)
    if name == "ours_full":
        return Router(dict(DEFAULT_WEIGHTS))
    if name.startswith("ablate_"):
        dropped = name[len("ablate_"):]
        w = {k: v for k, v in DEFAULT_WEIGHTS.items() if k != dropped}
        return Router(w)
    raise ValueError(f"unknown baseline: {name}")


ALL_SYSTEMS = (
    ["B0_accept_all", "B1_abstention_only", "B2_validators_only", "ours_full"]
    + [f"ablate_{s}" for s in SIGNALS]
)
