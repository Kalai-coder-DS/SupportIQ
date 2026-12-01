"""Transparent text preprocessing for customer messages.

The original message is never changed: every step works on a copy, and each step's
output is recorded so the UI can show exactly what happened and why.

Design choices
--------------
* Negations ("not", "never", "can't" -> "can not") are KEPT. They reverse meaning:
  "refund received" and "refund not received" are opposite tickets.
* scikit-learn's English stopword list also contains words that matter in support tickets
  ("bill", "call", "system", "empty", "again", "still"...). Those are kept too.
* URLs, email addresses, money amounts, order numbers and long ID-like numbers are replaced
  with readable placeholders (e.g. ``money_amount``). The model learns "a money amount was
  mentioned" rather than memorising one specific amount, and personal data is not kept in
  the processed text.
* Short numbers (up to 4 digits, e.g. "500 error", "3 days") are kept.
* No stemming/lemmatisation: a hand-written suffix stripper produced broken words
  ("charged" -> "charg"), and NLTK/spaCy would add large downloads. Phase 5 instead tests
  character n-grams, which let "refund" and "refunds" share features automatically.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from supportiq.data.pii import EMAIL_RE, find_pii

# --------------------------------------------------------------------- word lists
NEGATIONS = frozenset({"not", "no", "nor", "never", "none", "nothing", "nobody", "cannot",
                       "without", "neither", "nowhere"})
KEEP_DOMAIN_WORDS = frozenset({
    "again", "still", "already", "back", "bill", "call", "system", "empty", "full",
    "detail", "find", "found", "fill", "first", "last", "over", "off", "up", "down", "out",
    "only", "very", "give", "get", "amount", "move", "show", "top", "fire", "twice",
})
STOPWORDS = frozenset(ENGLISH_STOP_WORDS) - NEGATIONS - KEEP_DOMAIN_WORDS

PLACEHOLDERS = {"url_link", "email_address", "money_amount", "order_number", "long_number"}

# ------------------------------------------------------------------------ patterns
URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
MONEY_RE = re.compile(
    r"(?:[₹$£€]\s?\d[\d,]*(?:\.\d{1,2})?)"
    r"|(?:\b(?:rs\.?|inr|usd|eur|gbp)\s?\d[\d,]*(?:\.\d{1,2})?\b)"
    r"|(?:\b\d[\d,]*(?:\.\d{1,2})?\s?(?:rupees|dollars|euros|pounds|rs|inr|usd)\b)",
    re.IGNORECASE)
HASH_NUMBER_RE = re.compile(r"#\s?\d{3,}\b")
ORDER_WORD_NUMBER_RE = re.compile(
    r"\b((?:order|ord)(?:\s*(?:no\.?|number|id|ref))?[\s:#-]*)(\d{4,})\b", re.IGNORECASE)
LONG_NUMBER_RE = re.compile(r"\b\d{5,}\b")
DURATION_RE = re.compile(
    r"\b(\d{1,3}|a|an|one|two|three|four|five|six|seven|eight|nine|ten|few|several)\s+"
    r"(minute|hour|day|week|month|year)s?\b", re.IGNORECASE)

CONTRACTIONS = [
    (re.compile(r"\bwon'?t\b"), "will not"),
    (re.compile(r"\bcan'?t\b"), "can not"),
    (re.compile(r"\bcannot\b"), "can not"),
    (re.compile(r"\bshan'?t\b"), "shall not"),
    (re.compile(r"\bain'?t\b"), "is not"),
    (re.compile(r"(\w)n't\b"), r"\1 not"),
    (re.compile(r"(\w)'re\b"), r"\1 are"),
    (re.compile(r"(\w)'ve\b"), r"\1 have"),
    (re.compile(r"(\w)'ll\b"), r"\1 will"),
    (re.compile(r"(\w)'d\b"), r"\1 would"),
    (re.compile(r"\bi'm\b"), "i am"),
    (re.compile(r"(\w)'s\b"), r"\1"),  # possessive or "is": dropped, meaning rarely changes
]
# Common apostrophe-less forms customers type ("dont", "havent").
NO_APOSTROPHE = {"dont": "do not", "doesnt": "does not", "didnt": "did not", "isnt": "is not",
                 "wasnt": "was not", "werent": "were not", "havent": "have not",
                 "hasnt": "has not", "hadnt": "had not", "wont": "will not",
                 "cant": "can not", "couldnt": "could not", "shouldnt": "should not",
                 "wouldnt": "would not", "arent": "are not", "im": "i am"}
TOKEN_RE = re.compile(r"[a-z0-9_]+")


@dataclass
class Step:
    name: str
    explanation: str
    output: str


@dataclass
class PreprocessResult:
    original: str
    clean_text: str
    tokens: list[str]
    steps: list[Step] = field(default_factory=list)
    is_empty: bool = False
    removed_stopwords: list[str] = field(default_factory=list)
    kept_negations: list[str] = field(default_factory=list)


@dataclass
class ExtractedInfo:
    """Details found by fixed patterns (rule-based), shown to agents."""
    order_numbers: list[str] = field(default_factory=list)
    money_amounts: list[str] = field(default_factory=list)
    durations: list[str] = field(default_factory=list)
    urls: int = 0
    personal_data: list[str] = field(default_factory=list)  # kinds only, never the values

    def is_empty(self) -> bool:
        return not (self.order_numbers or self.money_amounts or self.durations or self.urls
                    or self.personal_data)


# ------------------------------------------------------------------------- helpers
def _is_missing(value) -> bool:
    """True for None and for pandas/NumPy missing values (NaN, NA, NaT)."""
    if value is None:
        return True
    if isinstance(value, str):
        return False
    import numpy as np
    import pandas as pd
    result = pd.isna(value)  # an array for list-like input, a bool for single values
    return bool(result) if isinstance(result, (bool, np.bool_)) else False


def _mask(text: str) -> str:
    text = URL_RE.sub(" url_link ", text)
    text = EMAIL_RE.sub(" email_address ", text)
    for m in sorted(find_pii(text), key=lambda m: -m.start):  # phones/cards
        text = text[:m.start] + f" {'long_number'} " + text[m.end:]
    text = MONEY_RE.sub(" money_amount ", text)
    text = HASH_NUMBER_RE.sub(" order_number ", text)
    # "order no: 55512" -> "order order_number" (here "no" means number, not a negation)
    text = ORDER_WORD_NUMBER_RE.sub(" order order_number ", text)
    text = LONG_NUMBER_RE.sub(" long_number ", text)
    return text


def _expand_contractions(text: str) -> str:
    for pattern, repl in CONTRACTIONS:
        text = pattern.sub(repl, text)
    return " ".join(NO_APOSTROPHE.get(w, w) for w in text.split(" "))


# ---------------------------------------------------------------------- pipeline
def preprocess(text: str | None, remove_stopwords: bool = True) -> PreprocessResult:
    """Run the full pipeline and record every step."""
    original = "" if _is_missing(text) else str(text)
    steps: list[Step] = []

    if not original.strip():
        return PreprocessResult(original=original, clean_text="", tokens=[], is_empty=True,
                                steps=[Step("Empty message check", "The message is empty, so "
                                            "there is nothing to analyse.", "")])

    t = unicodedata.normalize("NFKC", original)
    t = t.replace("’", "'").replace("‘", "'").replace("`", "'")
    t = re.sub(r"\s+", " ", t).strip()
    steps.append(Step("Tidy spacing and characters",
                      "Joins lines, removes extra spaces and turns curly quotes into normal "
                      "ones, so the same word always looks the same.", t))

    t = _mask(t)
    t = re.sub(r"\s+", " ", t).strip()
    steps.append(Step("Replace links, amounts and IDs",
                      "Web links, email addresses, phone numbers, money amounts, order numbers "
                      "and long ID numbers become labels such as 'money_amount'. The model "
                      "learns that an amount was mentioned, and no personal data is kept.", t))

    t = t.lower()
    steps.append(Step("Lowercase", "'Refund', 'REFUND' and 'refund' are treated as the same "
                      "word.", t))

    t = _expand_contractions(t)
    steps.append(Step("Expand short forms",
                      "\"haven't\" becomes \"have not\" and \"can't\" becomes \"can not\", so "
                      "the important word 'not' is never lost.", t))

    t = re.sub(r"[^a-z0-9_\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    steps.append(Step("Remove punctuation and symbols",
                      "Keeps letters, numbers and labels. Emoji and punctuation are removed "
                      "here (the sentiment step later reads the original message instead).",
                      t))

    tokens = TOKEN_RE.findall(t)
    steps.append(Step("Split into words (tokenise)",
                      f"The text is split into {len(tokens)} separate words.", " | ".join(tokens)))

    removed: list[str] = []
    if remove_stopwords:
        kept = []
        for tok in tokens:
            (removed if tok in STOPWORDS else kept).append(tok)
        tokens = kept
        steps.append(Step("Remove filler words",
                          "Very common words such as 'the', 'is' and 'my' are removed because "
                          "they rarely say what the problem is. Words like 'not', 'never', "
                          "'again' and 'still' are deliberately kept.", " ".join(tokens)))

    clean = " ".join(tokens)
    return PreprocessResult(
        original=original, clean_text=clean, tokens=tokens, steps=steps,
        is_empty=not tokens, removed_stopwords=removed,
        kept_negations=[tok for tok in tokens if tok in NEGATIONS])


def clean_text(text: str | None, remove_stopwords: bool = True) -> str:
    """Just the final processed text (used for model training and batch prediction)."""
    return preprocess(text, remove_stopwords=remove_stopwords).clean_text


def clean_series(texts, remove_stopwords: bool = True):
    """Process a pandas Series, keeping its index so results stay aligned to ticket IDs."""
    import pandas as pd
    s = pd.Series(texts) if not isinstance(texts, pd.Series) else texts
    return s.map(lambda x: clean_text(x, remove_stopwords=remove_stopwords))


def extract_info(text: str | None) -> ExtractedInfo:
    """Pull out order numbers, amounts and time periods with fixed patterns."""
    if _is_missing(text) or not str(text).strip():
        return ExtractedInfo()
    t = unicodedata.normalize("NFKC", str(text))
    pii_kinds = sorted({m.kind for m in find_pii(t)})
    orders = [re.sub(r"\s+", "", m.group()) for m in HASH_NUMBER_RE.finditer(t)]
    orders += [m.group(2) for m in ORDER_WORD_NUMBER_RE.finditer(t)
               if f"#{m.group(2)}" not in orders]
    money = [m.group().strip() for m in MONEY_RE.finditer(t)]
    durations = [m.group() for m in DURATION_RE.finditer(t)]
    return ExtractedInfo(order_numbers=list(dict.fromkeys(orders)),
                         money_amounts=list(dict.fromkeys(money)),
                         durations=list(dict.fromkeys(durations)),
                         urls=len(URL_RE.findall(t)), personal_data=pii_kinds)
