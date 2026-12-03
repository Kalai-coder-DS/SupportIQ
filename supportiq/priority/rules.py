"""Transparent, rule-based ticket priority.

This is a POINTS SYSTEM, not machine learning. Each rule looks for a kind of problem in the
customer's original message and, if found, adds points and records the exact words that
triggered it. The total decides the level:

    0-1 Low · 2-3 Medium · 4-5 High · 6+ Critical
    A possible security breach or unauthorised payment is always Critical.

Tone of wording counts for at most 1 point, so an angry message about a small issue stays
low and a polite message about a serious problem is not pushed down.
Every rule and weight is listed in RULES below and can be changed in one place.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from supportiq.nlp.preprocessing import DURATION_RE, _expand_contractions

LEVELS = ["Low", "Medium", "High", "Critical"]
BANDS = [(6, "Critical"), (4, "High"), (2, "Medium"), (0, "Low")]
TONE_THRESHOLD = -0.5
TONE_POINTS = 1


def _rx(*patterns: str) -> list[re.Pattern]:
    return [re.compile(p) for p in patterns]


WEEKDAY = r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)"

# (pattern, context that must ALSO appear somewhere in the message, or None)
_MONEY_OR_ACCOUNT = re.compile(r"\b(?:card|account|purchase|payment|charge|transaction|order)\b")
SECURITY = [
    (re.compile(r"\bhack(?:ed|ing)?\b"), None),
    (re.compile(r"\bunauthori[sz]ed\b"), None),
    (re.compile(r"\bfraud(?:ulent)?\b"), None),
    (re.compile(r"\bstolen\b"), None),
    (re.compile(r"\bsomeone (?:has )?(?:made|used|logged|accessed|changed|placed|ordered)\b"), None),
    (re.compile(r"\b(?:login|log-in|sign[- ]?in) (?:alert|attempt)s? from\b"), None),
    (re.compile(r"\bdevice i (?:do not|did not) (?:own|recogni[sz]e)\b"), None),
    (re.compile(r"\b(?:charge|payment|transaction|purchase)s? (?:that )?i (?:do not|did not) "
                r"recogni[sz]e\b"), None),
    # "a payment that I did not make", "orders that I never placed"
    (re.compile(r"\b(?:that|which) (?:i|we) (?:did not|never) (?:make|made|do|did|"
                r"authori[sz]e|place|placed|order|ordered)\b"), _MONEY_OR_ACCOUNT),
    # "I did not do this" (with money/account words elsewhere in the message)
    (re.compile(r"\b(?:i|we) (?:did not|never) (?:do|make|authori[sz]e) (?:this|that|it|these|them)\b"),
     _MONEY_OR_ACCOUNT),
    (re.compile(r"\bpassword (?:was|has been|got) (?:changed|reset)\b"),
     re.compile(r"\b(?:did not|never) (?:change|reset)\b|\bnot me\b")),
]


def _security_match(text: str) -> re.Match | None:
    hits = [m for pat, ctx in SECURITY
            if (m := pat.search(text)) and (ctx is None or ctx.search(text))]
    return min(hits, key=lambda m: m.start()) if hits else None


# (factor key, title, points, explanation, patterns)
RULES = [
    ("financial", "Money taken, owed or disputed", 2,
     "The customer has paid, been charged, or is waiting for money back.",
     _rx(r"\b(?:charged|debited|deducted|overcharged)\b",
         r"\b(?:i|we) (?:have )?paid\b|\bpaid for\b",
         r"\brefund (?:is |has )?(?:still|not|never|only|pending)\b|\brefund came only\b",
         r"\b(?:not|never) (?:received|got|get) (?:my |the |any )?(?:refund|money)\b",
         r"\bwhere is (?:my |the )?(?:refund|money|rest)\b|\b(?:my )?money back\b",
         r"\breturn my money\b|\bpartial refund\b|\bless than (?:what )?i paid\b",
         r"\b(?:extra|hidden|convenience) (?:fee|charge|money)\b",
         r"\basked (?:me )?for (?:extra|more)\b")),
    ("service", "Service not working", 2,
     "The customer cannot use part of the service (log in, pay, use the app or website).",
     _rx(r"\bnot (?:working|loading|opening|responding|work|load|open)\b",
         r"\b(?:can not|cannot|unable to|not able to|could not)\b.{0,25}?"
         r"\b(?:log ?in|sign ?in|access|open|pay|checkout|check out|place|use|get into|add)\b",
         r"\blocked out\b", r"\bcrash(?:es|ed|ing)?\b|\bjust closes\b|\bkeeps? closing\b",
         r"\bfreez(?:e|es|ing)\b", r"\b(?:site|website|app|server) is down\b",
         r"\berror\b", r"\bsomething went wrong\b", r"\bblank page\b", r"\bzero results\b",
         r"\b(?:transaction|payment) declined\b|\bkeeps saying (?:transaction )?declined\b",
         r"\b(?:otp|verification|reset) (?:code |email |mail |link )?(?:never|did not|not) "
         r"(?:came|come|arrive|arrived)\b")),
    ("repeated", "Repeated contact or repeated failed attempts", 2,
     "The customer has already tried more than once, or nobody has responded.",
     _rx(r"\bcontacted (?:you |support |customer care |your team )?(?:twice|again|\d+ times|"
         r"(?:two|three|four|several|many|multiple) times)\b",
         r"\b(?:second|third|fourth|fifth) (?:time|email|message|mail|call|request)\b",
         r"\balready (?:contacted|called|emailed|raised|complained|reported|asked)\b",
         r"\b(?:nobody|no one|no-one) (?:has )?(?:replied|responded|came|come|called|answered|helped)\b",
         r"\bno (?:reply|response|call)\b", r"\bstill no (?:reply|response|update)\b",
         r"\bpromised to (?:call|reply|refund|fix)\b",
         r"\b(?:reinstalled|tried) (?:it )?(?:twice|again|\d+ times|three times|several times)\b")),
    ("urgency", "Customer says it is urgent", 2,
     "The customer asked for it to be handled urgently.",
     _rx(r"\burgent(?:ly)?\b", r"\basap\b", r"\bimmediately\b", r"\bright away\b",
         r"\bas soon as possible\b", r"\bemergency\b", r"\btoday\b")),
    ("deadline", "Deadline or important event", 1,
     "There is a date or event the customer needs this for.",
     _rx(r"\b(?:birthday|wedding|anniversary|exam|flight|festival|diwali)\b",
         rf"\b(?:by|before|on) (?:tomorrow|tonight|{WEEKDAY})\b", r"\bfor an event\b")),
]
NOT_URGENT = _rx(r"\bnot urgent\b", r"\bno rush\b", r"\bno hurry\b",
                 r"\bwhen(?:ever)? you (?:get a chance|can)\b")
SINCE_RE = re.compile(rf"\bsince (?:last week|last month|{WEEKDAY})\b")
WORD_NUMS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
             "seven": 7, "eight": 8, "nine": 9, "ten": 10, "few": 3, "several": 3}


@dataclass
class Factor:
    key: str
    title: str
    points: int
    evidence: str
    explanation: str


@dataclass
class PriorityResult:
    level: str | None
    score: int
    factors: list[Factor] = field(default_factory=list)
    override: str | None = None        # reason when a rule forces Critical
    tone_checked: bool = False         # False when no tone score was available
    notes: list[str] = field(default_factory=list)
    is_empty: bool = False


def _normalise(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).lower()
    t = t.replace("’", "'").replace("‘", "'")
    t = re.sub(r"\s+", " ", t).strip()
    return _expand_contractions(t)


def _first_match(patterns, text) -> re.Match | None:
    hits = [m for p in patterns if (m := p.search(text))]
    return min(hits, key=lambda m: m.start()) if hits else None


def _quote(text: str, m: re.Match, pad: int = 25) -> str:
    start, end = max(0, m.start() - pad), min(len(text), m.end() + pad)
    return ("…" if start else "") + text[start:end].strip() + ("…" if end < len(text) else "")


def _elapsed_days(text: str) -> tuple[float, str] | None:
    best = None
    for m in DURATION_RE.finditer(text):
        qty, unit = m.group(1).lower(), m.group(2).lower()
        n = int(qty) if qty.isdigit() else WORD_NUMS.get(qty, 1)
        days = {"minute": 0, "hour": 0, "day": 1, "week": 7, "month": 30, "year": 365}[unit] * n
        if days >= 3 and (best is None or days > best[0]):
            best = (days, m.group())
    if best is None and (m := SINCE_RE.search(text)):
        best = (3, m.group())
    return best


def score_priority(text: str | None, tone_compound: float | None = None) -> PriorityResult:
    """Score one message. ``tone_compound`` is VADER's score, if available."""
    if text is None or not str(text).strip() or not re.search(r"[^\W_]", str(text)):
        return PriorityResult(level=None, score=0, is_empty=True)
    t = _normalise(str(text))
    factors: list[Factor] = []
    notes: list[str] = []

    not_urgent = _first_match(NOT_URGENT, t)
    for key, title, pts, why, patterns in RULES:
        m = _first_match(patterns, t)
        if not m:
            continue
        if key == "urgency" and not_urgent:
            notes.append(f"Urgency words ignored because the customer wrote "
                         f"“{_quote(t, not_urgent, 10)}”.")
            continue
        factors.append(Factor(key, title, pts, _quote(t, m), why))

    elapsed = _elapsed_days(t)
    if elapsed:
        factors.append(Factor("waiting", "Waiting a long time", 1, elapsed[1],
                              "The message mentions a wait of three days or more."))

    tone_checked = tone_compound is not None
    if tone_checked and tone_compound <= TONE_THRESHOLD:
        factors.append(Factor("tone", "Strongly negative wording", TONE_POINTS,
                              f"tone score {tone_compound:+.2f}",
                              "Very negative wording adds at most 1 point on its own."))

    score = sum(f.points for f in factors)
    override = None
    sec = _security_match(t)
    if sec:
        override = "Possible security breach or unauthorised payment"
        factors.insert(0, Factor("security", override, 0, _quote(t, sec),
                                 "Security and fraud reports are always Critical."))
        level = "Critical"
    else:
        level = next(name for limit, name in BANDS if score >= limit)
    return PriorityResult(level=level, score=score, factors=factors, override=override,
                          tone_checked=tone_checked, notes=notes)


def score_frame(df, text_col: str = "message", id_col: str = "ticket_id", tone_scores=None):
    """Priority for many tickets, keyed by ticket ID in input order."""
    import pandas as pd
    tones = list(tone_scores) if tone_scores is not None else [None] * len(df)
    results = [score_priority(t, s if s == s else None) for t, s in zip(df[text_col], tones)]
    return pd.DataFrame({id_col: list(df[id_col]),
                         "priority": pd.Series([r.level for r in results], dtype=object),
                         "priority_score": [r.score for r in results],
                         "priority_reasons": [reasons_text(r) for r in results]})


def reasons_text(result: PriorityResult) -> str:
    """One-line list of what raised the priority, for exports."""
    parts = ([result.override] if result.override else []) + \
            [f"{f.title} (+{f.points})" for f in result.factors if f.points]
    return "; ".join(parts)
