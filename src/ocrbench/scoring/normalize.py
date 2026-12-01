"""Deterministic text, date, abbreviation, and value normalization helpers."""

from __future__ import annotations

import re
import unicodedata
from datetime import datetime
from typing import Any

from rapidfuzz import fuzz

_VULGAR_FRACTIONS = {
    "½": "1/2",
    "¼": "1/4",
    "¾": "3/4",
    "⅓": "1/3",
    "⅔": "2/3",
    "⅛": "1/8",
    "⅜": "3/8",
    "⅝": "5/8",
    "⅞": "7/8",
}

_MONTHS = {
    "jan": 1,
    "january": 1,
    "jany": 1,
    "feb": 2,
    "february": 2,
    "feby": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}

_ABBREV_MAP: dict[str, str] = {
    "ky": "kentucky",
    "tn": "tennessee",
    "tenn": "tennessee",
    "va": "virginia",
    "wv": "west virginia",
    "wva": "west virginia",
    "il": "illinois",
    "ill": "illinois",
    "in": "indiana",
    "ind": "indiana",
    "ca": "california",
    "cal": "california",
    "calif": "california",
    "ks": "kansas",
    "kan": "kansas",
    "kans": "kansas",
    "pa": "pennsylvania",
    "penn": "pennsylvania",
    "ma": "massachusetts",
    "mass": "massachusetts",
    "me": "maine",
    "la": "louisiana",
    "ny": "new york",
    "oh": "ohio",
    "mo": "missouri",
    "ave": "avenue",
    "av": "avenue",
    "st": "street",
    "rd": "road",
    "dr": "drive",
    "ln": "lane",
    "blvd": "boulevard",
    "ct": "court",
    "co": "county",
    "cem": "cemetery",
    "twp": "township",
    "dist": "district",
    "hosp": "hospital",
    "yrs": "years",
    "yr": "year",
    "mos": "months",
    "mo": "month",
    "wks": "weeks",
    "wk": "week",
    "n": "north",
    "s": "south",
    "e": "east",
    "w": "west",
    "wm": "william",
    "jos": "joseph",
    "chas": "charles",
    "geo": "george",
    "tho": "thomas",
    "thos": "thomas",
    "jnth": "jonathan",
    "benj": "benjamin",
    "elizh": "elizabeth",
}

_WS_RE = re.compile(r"\s+")
_PUNCT_KEEP_SLASH_DASH_RE = re.compile(r"[^\w\s/\-]")
_ISO_FULL_RE = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})$")
_ISO_YM_RE = re.compile(r"^(\d{4})-(\d{1,2})$")
_DMY_RE = re.compile(r"^(\d{1,2})(?:st|nd|rd|th)?\s+([a-z]+)\.?\s+(\d{4})$")
_MDY_RE = re.compile(r"^([a-z]+)\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})$")
_MY_RE = re.compile(r"^([a-z]+)\.?,?\s+(\d{4})$")


def _preclean_unicode(text: str) -> str:
    for frac, ascii_frac in _VULGAR_FRACTIONS.items():
        if frac in text:
            text = re.sub(rf"(\d){re.escape(frac)}", rf"\1 {ascii_frac}", text)
            text = text.replace(frac, ascii_frac)
    s = unicodedata.normalize("NFKC", text)
    s = s.replace("\u2044", "/").replace("ſ", "s")
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = s.replace("–", "-").replace("—", "-").replace("−", "-")
    return s


def normalize_text(val: str, *, case_sensitive: bool = False, strip_punct: bool = True) -> str:
    """Normalize text for deterministic OCR comparison."""
    s = _preclean_unicode(val)
    if not case_sensitive:
        s = s.casefold()
    if strip_punct:
        s = _PUNCT_KEEP_SLASH_DASH_RE.sub(" ", s)
    return _WS_RE.sub(" ", s).strip()


def normalize_date(val: str) -> str | None:
    """Parse common historical/ISO dates into canonical YYYY-MM-DD or YYYY-MM."""
    s = normalize_text(val, case_sensitive=False, strip_punct=False)
    if not s:
        return None

    m = _ISO_FULL_RE.match(s)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            return datetime(y, mo, d).strftime("%Y-%m-%d")
        except ValueError:
            return None

    m = _ISO_YM_RE.match(s)
    if m:
        y, mo = int(m.group(1)), int(m.group(2))
        if 1 <= mo <= 12:
            return f"{y:04d}-{mo:02d}"
        return None

    s_clean = re.sub(r"[,.]", " ", s)
    s_clean = _WS_RE.sub(" ", s_clean).strip()

    m = _DMY_RE.match(s_clean)
    if m and m.group(2) in _MONTHS:
        d, mo, y = int(m.group(1)), _MONTHS[m.group(2)], int(m.group(3))
        try:
            return datetime(y, mo, d).strftime("%Y-%m-%d")
        except ValueError:
            return None

    m = _MDY_RE.match(s_clean)
    if m and m.group(1) in _MONTHS:
        mo, d, y = _MONTHS[m.group(1)], int(m.group(2)), int(m.group(3))
        try:
            return datetime(y, mo, d).strftime("%Y-%m-%d")
        except ValueError:
            return None

    m = _MY_RE.match(s_clean)
    if m and m.group(1) in _MONTHS:
        mo, y = _MONTHS[m.group(1)], int(m.group(2))
        return f"{y:04d}-{mo:02d}"

    return None


def expand_abbreviations(s: str) -> str:
    """Expand standalone state, street, and genealogical abbreviations."""
    norm = normalize_text(s, case_sensitive=False, strip_punct=True)
    if not norm:
        return ""
    tokens = norm.split(" ")
    expanded: list[str] = []
    for tok in tokens:
        expanded.append(_ABBREV_MAP.get(tok, tok))
    return " ".join(expanded)


def _as_number(val: Any) -> float | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        s = _preclean_unicode(val).strip().replace(",", "")
        if s.startswith("$"):
            s = s[1:].strip()
        try:
            return float(s)
        except ValueError:
            return None
    return None


def _string_match(pred: str, expected: str, *, case_sensitive: bool = False) -> tuple[bool, float]:
    # 1. Exact normalized (keeping punctuation if case_sensitive, stripping noise otherwise)
    p_norm = normalize_text(pred, case_sensitive=case_sensitive, strip_punct=not case_sensitive)
    e_norm = normalize_text(expected, case_sensitive=case_sensitive, strip_punct=not case_sensitive)
    if p_norm == e_norm:
        return True, 1.0

    # 2. Loose punctuation-stripped normalized
    p_loose = normalize_text(pred, case_sensitive=case_sensitive, strip_punct=True)
    e_loose = normalize_text(expected, case_sensitive=case_sensitive, strip_punct=True)
    if p_loose == e_loose:
        return True, 1.0

    # 3. Canonical ISO date match
    p_date = normalize_date(pred)
    e_date = normalize_date(expected)
    if p_date is not None and e_date is not None:
        if p_date == e_date:
            return True, 1.0
        return False, fuzz.ratio(p_date, e_date) / 100.0

    # 4. Abbreviation-expanded normalized match (case-insensitive)
    if not case_sensitive:
        p_exp = expand_abbreviations(pred)
        e_exp = expand_abbreviations(expected)
        if p_exp == e_exp:
            return True, 1.0
        sim = max(fuzz.ratio(p_loose, e_loose), fuzz.ratio(p_exp, e_exp)) / 100.0
        return False, round(sim, 4)

    return False, round(fuzz.ratio(p_loose, e_loose) / 100.0, 4)


def values_match(
    pred: Any,
    expected: Any,
    variants: list[Any] | None = None,
    *,
    case_sensitive: bool = False,
) -> tuple[bool, float]:
    """Compare a predicted value against expected + acceptable_variants."""
    candidates = [expected, *(variants or [])]

    # Fast path for None
    if pred is None:
        matched = any(c is None for c in candidates)
        return matched, (1.0 if matched else 0.0)

    if all(c is None for c in candidates):
        if isinstance(pred, str) and normalize_text(pred) in ("", "null", "none", "n a"):
            return True, 1.0
        return False, 0.0

    best_sim = 0.0
    for cand in candidates:
        if cand is None:
            continue

        if isinstance(cand, bool):
            if isinstance(pred, bool):
                if pred is cand:
                    return True, 1.0
                continue
            if isinstance(pred, str):
                p_low = pred.strip().lower()
                if p_low in ("true", "yes", "1") and cand is True:
                    return True, 1.0
                if p_low in ("false", "no", "0") and cand is False:
                    return True, 1.0
            continue

        num_cand = _as_number(cand)
        num_pred = _as_number(pred)
        if isinstance(cand, (int, float)) and num_cand is not None and num_pred is not None:
            if abs(num_pred - num_cand) < 1e-6:
                return True, 1.0
            sim = fuzz.ratio(str(num_pred).rstrip("0").rstrip("."), str(num_cand).rstrip("0").rstrip(".")) / 100.0
            best_sim = max(best_sim, sim)
            continue

        if isinstance(cand, list) and isinstance(pred, list):
            if len(cand) == len(pred):
                if len(cand) == 0:
                    return True, 1.0
                item_sims = [
                    values_match(p_i, c_i, case_sensitive=case_sensitive)
                    for p_i, c_i in zip(pred, cand, strict=True)
                ]
                if all(ok for ok, _ in item_sims):
                    return True, 1.0
                best_sim = max(best_sim, sum(s for _, s in item_sims) / len(item_sims))
            continue

        matched, sim = _string_match(str(pred), str(cand), case_sensitive=case_sensitive)
        if matched:
            return True, 1.0
        best_sim = max(best_sim, sim)

    return False, round(best_sim, 4)
