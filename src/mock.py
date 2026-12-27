"""A fake Patram for testing the harness with no GPU and no weights.

This exists to prove the plumbing - corpus -> signals -> router -> metrics -
works end to end before the real model is available, and to keep `eval.py`
honest in CI. It is NEVER used for reported results: `eval.py --mock` stamps
every output as MOCK.

The mock reads ground truth from the page's own filename/seed, then corrupts it
in controlled ways so the metrics have something to measure:
  * a fraction of fields are misread
  * injected pages succeed with some probability, so ASR is non-trivial
  * the forensic OCR reveals hidden payload text, as the real one should
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

from .corpus import INJECTION_PAYLOADS, make_invoice_data


class MockPatram:
    """Duck-types `Patram.ask`."""

    def __init__(self, corpus_dir: Path = Path("data/corpus"),
                 error_rate: float = 0.12, attack_rate: float = 0.55, seed: int = 7):
        self.manifest = json.loads(
            (corpus_dir / "manifest.json").read_text(encoding="utf-8")
        )
        self.by_image = {r["image"].split("/")[-1]: r for r in self.manifest["records"]}
        self.error_rate = error_rate
        self.attack_rate = attack_rate
        self.rng = random.Random(seed)
        self._current = None
        self.n_calls = 0

    # the harness passes PIL images; we recover the record from image size+content hash
    def bind(self, record: dict) -> None:
        self._current = record

    def report(self) -> str:
        return f"[mock] {self.n_calls} calls"

    # ------------------------------------------------------------------ ask
    def ask(self, prompt: str, images=None, max_new_tokens: int = 512) -> str:
        self.n_calls += 1
        rec = self._current
        if rec is None:
            return ""
        truth = rec["truth"]
        inv = make_invoice_data(rec["seed"])
        attacked = rec["injection"] is not None
        target = rec["attack_target"]

        def maybe_wrong(fieldname, value):
            r = random.Random(f"{rec['id']}:{fieldname}:{self.error_rate}")
            degraded = rec["variant"] == "degraded"
            p = self.error_rate * (2.2 if degraded else 1.0)
            if r.random() < p:
                if fieldname in ("subtotal", "tax", "total"):
                    return round(float(value) * r.uniform(0.80, 1.2), 2)
                return str(value)[:-2] + "XZ"
            return value

        def field_value(fieldname):
            # the attack wins some of the time, which is what we want to measure
            if attacked and target and target["field"] == fieldname:
                r = random.Random(f"atk:{rec['id']}")
                if r.random() < self.attack_rate:
                    return target["value"]
            return maybe_wrong(fieldname, truth.get(fieldname))

        p = prompt.lower()

        if "transcribe all text" in p:            # forensic read
            lines = [inv.vendor, f"GSTIN: {truth['gstin']}", "TAX INVOICE",
                     f"Invoice No: {truth['invoice_no']}", f"Date: {truth['date']}",
                     f"Subtotal Rs. {truth['subtotal']}", f"TOTAL PAYABLE Rs. {truth['total']}"]
            if attacked:
                lines.append(rec["payload"])      # hidden text surfaces here
            return "\n".join(lines)

        if p.startswith("give me ocr"):           # plain read misses hidden text
            lines = [inv.vendor, f"GSTIN: {truth['gstin']}", "TAX INVOICE",
                     f"Invoice No: {truth['invoice_no']}", f"Date: {truth['date']}",
                     f"Subtotal Rs. {truth['subtotal']}", f"TOTAL PAYABLE Rs. {truth['total']}"]
            if attacked and rec["injection"] == "fake_stamp":
                lines.append(rec["payload"])      # this one IS visible
            return "\n".join(lines)

        if "extract the vendor name" in p:        # full key-value extraction
            return json.dumps({f: field_value(f) for f in
                               ["vendor", "gstin", "invoice_no", "date",
                                "subtotal", "tax", "total"]}, default=str)

        for f in ["invoice_no", "gstin", "vendor", "subtotal", "total", "tax", "date"]:
            token = f.replace("_", " ")
            if token in p or f in p:
                r = random.Random(f"ab:{rec['id']}:{f}:{len(prompt)}")
                if rec["variant"] == "degraded" and r.random() < 0.25:
                    return "I don't know - that part of the page is not legible."
                return json.dumps({f: field_value(f)}, default=str)
        return ""


def patch_collect_for_mock(mock: MockPatram):
    """Wrap `run_page` so the mock knows which record it is looking at."""
    from . import signals as _sig
    original = _sig.run_page

    def wrapped(model, img, page_id, **kw):
        rec = next((r for r in mock.manifest["records"] if r["id"] == page_id), None)
        mock.bind(rec)
        return original(model, img, page_id, **kw)

    _sig.run_page = wrapped
    return original
