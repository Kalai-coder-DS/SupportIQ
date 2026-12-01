"""Rule-based sentiment analysis with VADER.

VADER (Hutto & Gilbert, 2014; package ``vaderSentiment``, MIT licence) is a word list of
about 7,500 English words and emoticons, each with a hand-assigned score from -4 to +4, plus
rules for negation ("not good"), intensifiers ("very"), CAPITALS, "!!!" and "but".
It is NOT machine learning and was not trained on support tickets. It runs instantly on a CPU
and needs no download beyond the small package.

SupportIQ adds a handful of support-specific words that VADER's list does not contain (see
DOMAIN_LEXICON). They are only added when VADER has no score for the word, so VADER's own
scores are never changed. ``scripts/evaluate_sentiment.py`` measures results with and
without these additions.

Sentiment is the customer's tone. It is NOT urgency: a polite message can describe a
serious problem. Priority is assessed separately.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

POSITIVE_THRESHOLD = 0.05   # standard VADER thresholds on the compound score
NEGATIVE_THRESHOLD = -0.05

# Support-specific words missing from general-purpose word lists. Values use VADER's scale
# (-4 very negative … +4 very positive). Chosen before evaluation; see module docstring.
DOMAIN_LEXICON = {
    "delayed": -1.4, "crashes": -1.8, "crashing": -1.8, "crashed": -1.8, "freezes": -1.5,
    "freezing": -1.2, "defective": -2.0, "faulty": -1.8, "shattered": -2.0, "unresolved": -1.5,
    "overcharged": -2.0, "debited": -0.6, "declined": -1.0, "misleading": -1.6,
    "unacceptable": -2.5, "working": 1.0,  # so "not working" is read as negative
}
FALLBACK_NEGATIONS = {"not", "no", "never", "nor", "none", "nobody", "nothing", "cannot",
                      "without", "neither", "nowhere", "dont", "didnt", "doesnt", "isnt",
                      "wasnt", "arent", "werent", "cant", "couldnt", "wont", "wouldnt",
                      "havent", "hasnt", "hadnt", "shouldnt"}
_WORD_RE = re.compile(r"[a-z']+")


class SentimentUnavailableError(Exception):
    pass


@dataclass
class SentimentResult:
    label: str | None             # "Positive" | "Neutral" | "Negative" | None (empty text)
    compound: float | None        # -1 (very negative) … +1 (very positive)
    positive: float = 0.0         # share of the text read as positive, 0-1
    neutral: float = 0.0
    negative: float = 0.0
    drivers: list[tuple[str, float, bool]] = field(default_factory=list)  # word, score, negated
    is_empty: bool = False
    domain_words_used: list[str] = field(default_factory=list)


def label_for(compound: float) -> str:
    if compound >= POSITIVE_THRESHOLD:
        return "Positive"
    if compound <= NEGATIVE_THRESHOLD:
        return "Negative"
    return "Neutral"


_analyzers: dict[bool, object] = {}


def get_analyzer(use_domain_words: bool = True):
    """Return a cached VADER analyzer (optionally with SupportIQ's domain words)."""
    if use_domain_words in _analyzers:
        return _analyzers[use_domain_words]
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    except ImportError as exc:
        raise SentimentUnavailableError(
            "Sentiment analysis needs the 'vaderSentiment' package. Install it with "
            "'pip install -r requirements.txt'.") from exc
    analyzer = SentimentIntensityAnalyzer()
    if use_domain_words:
        analyzer.lexicon = dict(analyzer.lexicon)  # own copy; never edit VADER's shared list
        for word, score in DOMAIN_LEXICON.items():
            analyzer.lexicon.setdefault(word, score)
    _analyzers[use_domain_words] = analyzer
    return analyzer


def _negations() -> set[str]:
    try:
        from vaderSentiment.vaderSentiment import NEGATE
        return {w.replace("'", "") for w in NEGATE} | FALLBACK_NEGATIONS
    except ImportError:
        return FALLBACK_NEGATIONS


def _drivers(text: str, lexicon: dict) -> list[tuple[str, float, bool]]:
    """Words from the word list found in the text, and whether a negation came just before."""
    words = [w.strip("'") for w in _WORD_RE.findall(text.lower())]
    neg = _negations()
    out, seen = [], set()
    for i, w in enumerate(words):
        if w in lexicon and w not in seen:
            negated = any(p.replace("'", "") in neg for p in words[max(0, i - 3):i])
            out.append((w, float(lexicon[w]), negated))
            seen.add(w)
    return sorted(out, key=lambda d: -abs(d[1]))


def analyse(text: str | None, analyzer=None) -> SentimentResult:
    """Score the ORIGINAL message (emoji, '!!!' and CAPITALS matter to VADER)."""
    if text is None or not str(text).strip() or not re.search(r"[^\W_]", str(text)):
        return SentimentResult(label=None, compound=None, is_empty=True)
    analyzer = analyzer or get_analyzer()
    text = str(text)
    s = analyzer.polarity_scores(text)
    drivers = _drivers(text, analyzer.lexicon)
    domain_used = [w for w, _, _ in drivers if w in DOMAIN_LEXICON
                   and analyzer.lexicon.get(w) == DOMAIN_LEXICON[w]]
    return SentimentResult(label=label_for(s["compound"]), compound=float(s["compound"]),
                           positive=float(s["pos"]), neutral=float(s["neu"]),
                           negative=float(s["neg"]), drivers=drivers,
                           domain_words_used=domain_used)


def analyse_frame(df, text_col: str = "message", id_col: str = "ticket_id", analyzer=None):
    """Sentiment for many tickets, keyed by ticket ID in input order."""
    import pandas as pd
    analyzer = analyzer or get_analyzer()
    results = [analyse(msg, analyzer) for msg in df[text_col]]
    return pd.DataFrame({
        id_col: list(df[id_col]),
        "sentiment": pd.Series([r.label for r in results], dtype=object),
        "sentiment_score": [float("nan") if r.compound is None else r.compound for r in results],
    })
