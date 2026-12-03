"""Add the analysis results (category, tone, priority) to a table of tickets.

Results are calculated from each ticket's message every time they are needed, so they always
match the current model and rules. Rows stay keyed by ticket_id in the input order.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from supportiq.models import classifier
from supportiq.priority import rules
from supportiq.sentiment import vader

ANALYSIS_COLUMNS = ["predicted_category", "confidence", "is_uncertain", "tone", "tone_score",
                    "priority", "priority_score", "priority_reasons"]


@dataclass
class EnrichResult:
    df: pd.DataFrame
    notes: list[str] = field(default_factory=list)   # what could not be calculated, and why
    model_available: bool = True
    tone_available: bool = True


def enrich(tickets: pd.DataFrame, model=None, analyzer=None) -> EnrichResult:
    df = tickets.copy().reset_index(drop=True)
    notes: list[str] = []
    model_ok = tone_ok = True

    try:
        preds = classifier.predict_frame(df, model=model)
        df["predicted_category"] = pd.Series(list(preds["predicted_category"]), dtype=object)
        df["confidence"] = preds["confidence"].values
        df["is_uncertain"] = preds["is_uncertain"].values
    except classifier.ModelUnavailableError as exc:
        model_ok = False
        notes.append(f"Category predictions unavailable: {exc}")
        df["predicted_category"] = pd.Series([None] * len(df), dtype=object)
        df["confidence"] = np.nan
        df["is_uncertain"] = False

    try:
        tones = vader.analyse_frame(df, analyzer=analyzer)
        df["tone"] = pd.Series(list(tones["sentiment"]), dtype=object)
        df["tone_score"] = tones["sentiment_score"].values
    except vader.SentimentUnavailableError as exc:
        tone_ok = False
        notes.append(f"Tone of wording unavailable: {exc}")
        df["tone"] = pd.Series([None] * len(df), dtype=object)
        df["tone_score"] = np.nan

    prio = rules.score_frame(df, tone_scores=df["tone_score"].tolist())
    df["priority"] = pd.Series(list(prio["priority"]), dtype=object)
    df["priority_score"] = prio["priority_score"].values
    df["priority_reasons"] = prio["priority_reasons"].values
    if not tone_ok:
        notes.append("Priority was calculated without the tone point.")

    for col in ("created_at", "resolved_at"):
        if col in df:
            df[col] = pd.to_datetime(df[col], errors="coerce", format="mixed")
    return EnrichResult(df, notes, model_ok, tone_ok)
