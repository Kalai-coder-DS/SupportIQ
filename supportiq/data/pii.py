"""Lightweight, rule-based detection and redaction of personal data in free text.

Detects email addresses, phone numbers (10-15 digits) and payment-card numbers
(13-19 digits passing the Luhn checksum). This is pattern matching, not a guarantee:
it can miss unusual formats and occasionally flag long reference numbers as phones.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
CARD_CANDIDATE_RE = re.compile(r"(?<![\d\w])(?:\d[ -]?){12,18}\d(?![\d\w])")
PHONE_CANDIDATE_RE = re.compile(r"(?<![\w+])\+?\(?\d[\d\s().-]{8,18}\d(?![\w])")


@dataclass(frozen=True)
class PiiMatch:
    kind: str  # "email" | "phone" | "card"
    start: int
    end: int
    text: str


def luhn_valid(digits: str) -> bool:
    total, parity = 0, len(digits) % 2
    for i, ch in enumerate(digits):
        d = int(ch)
        if i % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _overlaps(span: tuple[int, int], taken: list[tuple[int, int]]) -> bool:
    return any(span[0] < e and s < span[1] for s, e in taken)


def find_pii(text: str | None) -> list[PiiMatch]:
    if not isinstance(text, str) or not text:
        return []
    matches: list[PiiMatch] = []
    taken: list[tuple[int, int]] = []

    for m in EMAIL_RE.finditer(text):
        matches.append(PiiMatch("email", m.start(), m.end(), m.group()))
        taken.append(m.span())

    for m in CARD_CANDIDATE_RE.finditer(text):
        digits = re.sub(r"\D", "", m.group())
        if 13 <= len(digits) <= 19 and luhn_valid(digits) and not _overlaps(m.span(), taken):
            matches.append(PiiMatch("card", m.start(), m.end(), m.group()))
            taken.append(m.span())

    for m in PHONE_CANDIDATE_RE.finditer(text):
        digits = re.sub(r"\D", "", m.group())
        if 10 <= len(digits) <= 15 and not _overlaps(m.span(), taken):
            matches.append(PiiMatch("phone", m.start(), m.end(), m.group()))
            taken.append(m.span())

    return sorted(matches, key=lambda x: x.start)


def redact(text: str | None) -> str:
    """Replace detected personal data with placeholders such as [EMAIL]."""
    if not text:
        return text or ""
    out, last = [], 0
    for m in find_pii(text):
        out.append(text[last:m.start])
        out.append(f"[{m.kind.upper()}]")
        last = m.end
    out.append(text[last:])
    return "".join(out)
