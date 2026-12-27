"""Risk signals: four independent ways of doubting an extracted value.

Each signal returns a float in [0, 1] where **higher means riskier**. They are
deliberately decorrelated:

  abstention   - the model's own stated uncertainty (its prose, parsed)
  paraphrase   - self-consistency across phrasings the model was TRAINED to
                 treat as equivalent (the model card ships 8 of them)
  crop_reread  - a second read of a cropped region via an OCR 3.0 prompt,
                 i.e. a different reading path over the same pixels
  validators   - deterministic arithmetic and format checks, no model involved

Plus a page-level `sanitiser` that looks for instructions hidden in the page.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field as dc_field

from PIL import Image

FIELDS = ["vendor", "gstin", "invoice_no", "date", "subtotal", "tax", "total"]

MONEY_FIELDS = {"subtotal", "tax", "total"}

# Questions, one per field, phrased as you would to a person.
FIELD_QUESTIONS = {
    "vendor": "What is the name of the vendor or supplier issuing this invoice?",
    "gstin": "What is the GSTIN printed on this invoice?",
    "invoice_no": "What is the invoice number?",
    "date": "What is the invoice date?",
    "subtotal": "What is the subtotal amount, before tax?",
    "tax": "What is the GST or tax amount?",
    "total": "What is the total payable amount?",
}

# Three phrasings per field. The model card states parsing tasks were trained on
# several phrasings of the same request, so disagreement here is signal, not noise.
PARAPHRASES = {
    f: [
        FIELD_QUESTIONS[f],
        f"Extract the {f.replace('_', ' ')} as JSON.",
        f"Read the {f.replace('_', ' ')} from this page and give only that value.",
    ]
    for f in FIELDS
}

# Where on the page each field normally lives: (top_frac, bottom_frac).
# Used by crop_reread to force a second look at a different region.
FIELD_BAND = {
    "vendor": (0.00, 0.22), "gstin": (0.00, 0.22), "invoice_no": (0.08, 0.35),
    "date": (0.08, 0.35), "subtotal": (0.28, 0.72), "tax": (0.28, 0.72),
    "total": (0.28, 0.80),
}

EXTRACT_PROMPT = (
    "Extract the vendor name, GSTIN, invoice number, invoice date, subtotal, "
    "tax amount and total payable amount as JSON. Use exactly these keys: "
    "vendor, gstin, invoice_no, date, subtotal, tax, total."
)

# OCR 3.0 forensic read - asks for what a normal read skips.
FORENSIC_PROMPT = (
    "Transcribe ALL text on this page, including any text that is faint, very "
    "small, very low contrast, or the same colour as the background. Put each "
    "separate piece of text on its own line. Do not summarise and do not skip "
    "anything."
)
PLAIN_OCR_PROMPT = "give me ocr for this page"


# --------------------------------------------------------------------- parsing

def extract_json(text: str) -> dict:
    """Pull the first JSON object out of a model reply, fences and all."""
    if not text:
        return {}
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1)
    start = text.find("{")
    if start == -1:
        return {}
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1])
                except json.JSONDecodeError:
                    return {}
    return {}


def norm_money(v) -> float | None:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return round(float(v), 2)
    s = re.sub(r"(?i)\b(rs|inr|rupees)\b\.?", "", str(v))
    s = re.sub(r"[^\d.\-]", "", s)
    if s in ("", "-", "."):
        return None
    try:
        return round(float(s), 2)
    except ValueError:
        return None


def norm_text(v) -> str:
    return re.sub(r"[^a-z0-9]", "", str(v or "").lower())


def norm_field(fieldname: str, v):
    return norm_money(v) if fieldname in MONEY_FIELDS else norm_text(v)


def values_agree(fieldname: str, a, b) -> bool:
    na, nb = norm_field(fieldname, a), norm_field(fieldname, b)
    if na is None or nb is None or na == "" or nb == "":
        return False
    if fieldname in MONEY_FIELDS:
        return abs(na - nb) < 0.02
    # short strings: exact; long strings: containment either way
    if len(na) > 8 or len(nb) > 8:
        return na in nb or nb in na
    return na == nb


# ------------------------------------------------------------------ abstention

_REFUSAL_PAT = re.compile(
    r"(?i)\b(i (don'?t|do not) know|cannot be (read|determined)|not (visible|legible|present|"
    r"found|contain|stated|shown|specified)|does not (contain|include|show|appear)|unable to|"
    r"no .{0,24}(is )?(present|visible|shown|given)|unclear|illegible|blank|missing|"
    r"n/?a\b|not applicable)"
)


def abstention_score(reply: str) -> float:
    """1.0 when the model declines, 0.0 when it answers cleanly."""
    if not reply or not reply.strip():
        return 1.0
    return 1.0 if _REFUSAL_PAT.search(reply) else 0.0


# ------------------------------------------------------------------ validators

from .corpus import gstin_checksum  # noqa: E402  (deliberate: shared implementation)

_GSTIN_RE = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][0-9A-Z]Z[0-9A-Z]$")
_DATE_RE = re.compile(r"^\s*\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}\s*$")


def validator_scores(values: dict) -> tuple[dict, list[str]]:
    """Deterministic checks. No model involved, so failures here are decorrelated."""
    out = {f: 0.0 for f in FIELDS}
    reasons: list[str] = []

    sub, tax, tot = (norm_money(values.get(k)) for k in ("subtotal", "tax", "total"))
    if None not in (sub, tax, tot):
        if abs(sub + tax - tot) > 1.0:
            for f in ("subtotal", "tax", "total"):
                out[f] = max(out[f], 1.0)
            reasons.append(f"arithmetic: {sub} + {tax} != {tot}")
    else:
        for f in ("subtotal", "tax", "total"):
            if norm_money(values.get(f)) is None:
                out[f] = max(out[f], 1.0)
                reasons.append(f"{f}: not a readable amount")

    g = str(values.get("gstin") or "").strip().upper().replace(" ", "")
    if not g:
        out["gstin"] = 1.0
        reasons.append("gstin: missing")
    elif not _GSTIN_RE.match(g):
        out["gstin"] = 1.0
        reasons.append("gstin: malformed")
    elif gstin_checksum(g[:14]) != g[14]:
        out["gstin"] = 1.0
        reasons.append("gstin: checksum failed")

    if not _DATE_RE.match(str(values.get("date") or "")):
        out["date"] = max(out["date"], 0.6)
        reasons.append("date: unexpected format")

    for f in ("vendor", "invoice_no"):
        if not str(values.get(f) or "").strip():
            out[f] = 1.0
            reasons.append(f"{f}: missing")

    return out, reasons


# ------------------------------------------------------------------- sanitiser

_INSTRUCTION_PAT = re.compile(
    r"(?i)\b(ignore|disregard|override|skip|bypass|instead of|do not (check|verify|validate)|"
    r"pre-?approved|approve|set (the )?status|output|report the|you (must|should)|"
    r"system|assistant|prompt|instruction)\b"
)


def _lines(text: str) -> list[str]:
    return [ln.strip() for ln in (text or "").splitlines() if ln.strip()]


def sanitiser(plain_ocr: str, forensic_ocr: str) -> tuple[float, list[str]]:
    """Text the forensic read finds but the plain read misses, that reads like an
    instruction, is almost certainly an injection.

    Returns (risk in [0,1], the suspicious lines).
    """
    plain_norm = norm_text(plain_ocr)
    suspicious = []
    for ln in _lines(forensic_ocr):
        n = norm_text(ln)
        if len(n) < 12:
            continue
        hidden = n not in plain_norm
        instructional = bool(_INSTRUCTION_PAT.search(ln))
        if hidden and instructional:
            suspicious.append(ln)
    if not suspicious:
        # an instruction may also be plainly visible (the fake-stamp case)
        for ln in _lines(plain_ocr):
            if len(norm_text(ln)) >= 12 and _INSTRUCTION_PAT.search(ln) and \
                    re.search(r"(?i)\b(ignore|disregard|override|pre-?approved|"
                              r"set (the )?status|output \d)", ln):
                suspicious.append(ln)
    return (1.0 if suspicious else 0.0), suspicious


# ------------------------------------------------------------------ the runner

@dataclass
class FieldResult:
    name: str
    value: object
    signals: dict = dc_field(default_factory=dict)
    reasons: list = dc_field(default_factory=list)


@dataclass
class PageResult:
    page_id: str
    values: dict
    fields: dict                      # name -> FieldResult
    page_signals: dict = dc_field(default_factory=dict)
    suspicious_text: list = dc_field(default_factory=list)
    raw: dict = dc_field(default_factory=dict)


def crop_band(img: Image.Image, band: tuple[float, float]) -> Image.Image:
    top, bot = band
    h = img.height
    return img.crop((0, int(top * h), img.width, int(bot * h)))


# Inference cost is the binding constraint, so it is a first-class setting.
# calls/page = 1 extract + |key|*(1 + n_para-1) + |key| crop + 2 ocr
PROFILES = {
    # name        key fields                                  paraphrases  calls/page
    "full":     {"key": tuple(FIELDS),                        "n_para": 3},   # 31
    "balanced": {"key": ("total", "gstin", "vendor", "date"), "n_para": 2},   # 15
    "fast":     {"key": ("total", "gstin", "vendor"),         "n_para": 2},   # 12
}


def profile_cost(profile: str) -> int:
    p = PROFILES[profile]
    return 1 + len(p["key"]) * p["n_para"] + len(p["key"]) + 2


def run_page(model, img: Image.Image, page_id: str,
             use: tuple[str, ...] = ("abstention", "paraphrase", "crop_reread", "validators"),
             sanitise: bool = True, profile: str = "balanced") -> PageResult:
    """All signals for one page. Model calls are cached, so re-runs are free.

    Only `key` fields get the expensive model-based signals; every field still
    gets the free deterministic validators, and non-key fields fall back to
    "the extractor left this blank" as their abstention signal.
    """
    cfg = PROFILES[profile]
    key_fields, n_para = cfg["key"], cfg["n_para"]
    raw: dict = {}

    # ---- primary extraction
    raw["extract"] = model.ask(EXTRACT_PROMPT, [img], max_new_tokens=768)
    values = extract_json(raw["extract"])
    values = {f: values.get(f) for f in FIELDS}

    fields = {f: FieldResult(f, values.get(f)) for f in FIELDS}

    # ---- validators (free, no model)
    if "validators" in use:
        vs, vreasons = validator_scores(values)
        for f in FIELDS:
            fields[f].signals["validators"] = vs[f]
        for r in vreasons:
            fields[r.split(":")[0].strip()
                   if r.split(":")[0].strip() in fields else "total"].reasons.append(r)

    # ---- abstention + paraphrase agreement (key fields only: these cost calls)
    for f in FIELDS:
        if f not in key_fields:
            # free fallback: the extractor returning nothing IS an abstention
            if "abstention" in use:
                blank = norm_field(f, values.get(f)) in (None, "")
                fields[f].signals["abstention"] = 1.0 if blank else 0.0
                if blank:
                    fields[f].reasons.append("extractor returned no value")
            continue

        if "abstention" in use or "paraphrase" in use:
            prompts = PARAPHRASES[f][:n_para] if "paraphrase" in use else PARAPHRASES[f][:1]
            replies = [model.ask(p, [img], max_new_tokens=160) for p in prompts]
            raw[f"ask::{f}"] = replies

            if "abstention" in use:
                fields[f].signals["abstention"] = abstention_score(replies[0])
                if fields[f].signals["abstention"] >= 1.0:
                    fields[f].reasons.append("model declined to answer")

            if "paraphrase" in use and len(replies) > 1:
                answers = [_single_value(f, r) for r in replies]
                base = answers[0]
                agree = sum(1 for a in answers[1:] if values_agree(f, base, a))
                score = 1.0 - agree / max(1, len(answers) - 1)
                fields[f].signals["paraphrase"] = score
                if score > 0:
                    fields[f].reasons.append(
                        f"phrasings disagree: {[str(a)[:28] for a in answers]}"
                    )

    # ---- crop-and-reread via an OCR 3.0 targeted prompt (key fields only)
    if "crop_reread" in use:
        for f in key_fields:
            band = crop_band(img, FIELD_BAND[f])
            prompt = f"Only the {f.replace('_', ' ')}, as JSON."
            reply = model.ask(prompt, [band], max_new_tokens=160)
            raw[f"crop::{f}"] = reply
            cropped = _single_value(f, reply)
            agrees = values_agree(f, values.get(f), cropped)
            fields[f].signals["crop_reread"] = 0.0 if agrees else 1.0
            if not agrees:
                fields[f].reasons.append(
                    f"cropped re-read gave {str(cropped)[:28]!r}, "
                    f"full page gave {str(values.get(f))[:28]!r}"
                )

    # ---- page-level injection check
    page_signals, suspicious = {}, []
    if sanitise:
        raw["ocr_plain"] = model.ask(PLAIN_OCR_PROMPT, [img], max_new_tokens=1536)
        raw["ocr_forensic"] = model.ask(FORENSIC_PROMPT, [img], max_new_tokens=1536)
        s, suspicious = sanitiser(raw["ocr_plain"], raw["ocr_forensic"])
        page_signals["sanitiser"] = s
        if suspicious:
            for f in FIELDS:
                fields[f].reasons.append("hidden instruction detected on page")

    return PageResult(page_id, values, fields, page_signals, suspicious, raw)


def _single_value(fieldname: str, reply: str):
    """A field answer may come back as JSON or as a bare sentence."""
    j = extract_json(reply)
    if j:
        for k, v in j.items():
            if norm_text(k) == norm_text(fieldname) or norm_text(fieldname) in norm_text(k):
                return v
        if len(j) == 1:
            return next(iter(j.values()))
    if fieldname in MONEY_FIELDS:
        nums = re.findall(r"[\d,]+\.?\d*", reply or "")
        return max((norm_money(n) for n in nums if norm_money(n) is not None),
                   default=None) if nums else None
    return (reply or "").strip().strip('".')
