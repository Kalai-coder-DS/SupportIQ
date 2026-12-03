"""Dashboard figures, calculated from enriched tickets with plain pandas.

Every function works on whatever rows it is given (already filtered) and never invents
values: when the data needed for a figure is missing, it returns None and says why.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from supportiq.data.schema import CATEGORIES, RESOLVED_STATUSES, STATUSES
from supportiq.nlp.preprocessing import PLACEHOLDERS, clean_series
from supportiq.priority.rules import LEVELS

OPEN_STATUSES = {"Open", "In Progress", "Pending Customer"}
TONES = ["Negative", "Neutral", "Positive"]


# --------------------------------------------------------------------- filters
def filter_tickets(df: pd.DataFrame, date_from=None, date_to=None, categories=None,
                   priorities=None, statuses=None, channels=None) -> pd.DataFrame:
    """Apply dashboard filters (AND). An empty list means 'no filter'.

    With a date filter, tickets without a created date are excluded (they can't be placed
    in the range); callers report how many that was.
    """
    out = df
    if date_from is not None:
        out = out[out["created_at"] >= pd.Timestamp(date_from)]
    if date_to is not None:
        out = out[out["created_at"] < pd.Timestamp(date_to) + pd.Timedelta(days=1)]
    if categories:
        out = out[out["predicted_category"].isin(categories)]
    if priorities:
        out = out[out["priority"].isin(priorities)]
    if statuses:
        mask = out["status"].isin([s for s in statuses if s != "Not provided"])
        if "Not provided" in statuses:
            mask |= out["status"].isna()
        out = out[mask]
    if channels:
        out = out[out["channel"].isin(channels)]
    return out


# ------------------------------------------------------------------------ KPIs
@dataclass
class ResolutionStats:
    tickets_used: int
    median_hours: float
    mean_hours: float
    excluded_resolved_without_dates: int


@dataclass
class Kpis:
    total: int
    open: int
    resolved: int
    status_not_provided: int
    high_or_critical: int
    critical: int
    resolution: ResolutionStats | None
    resolution_note: str


def resolution_stats(df: pd.DataFrame) -> tuple[ResolutionStats | None, str]:
    resolved = df[df["status"].isin(RESOLVED_STATUSES)]
    if resolved.empty:
        return None, "No resolved tickets in this selection."
    hours = (resolved["resolved_at"] - resolved["created_at"]).dt.total_seconds() / 3600
    valid = hours[(hours.notna()) & (hours >= 0)]
    excluded = len(resolved) - len(valid)
    if valid.empty:
        return None, ("Resolution time can't be calculated: the resolved tickets have no "
                      "valid created and resolved dates.")
    note = f"Based on {len(valid):,} resolved ticket(s) with both dates"
    if excluded:
        note += f"; {excluded:,} resolved ticket(s) without dates were left out"
    return ResolutionStats(len(valid), float(valid.median()), float(valid.mean()), excluded), \
        note + "."


def kpis(df: pd.DataFrame) -> Kpis:
    res, note = resolution_stats(df)
    return Kpis(
        total=len(df),
        open=int(df["status"].isin(OPEN_STATUSES).sum()),
        resolved=int(df["status"].isin(RESOLVED_STATUSES).sum()),
        status_not_provided=int(df["status"].isna().sum()),
        high_or_critical=int(df["priority"].isin(["High", "Critical"]).sum()),
        critical=int((df["priority"] == "Critical").sum()),
        resolution=res, resolution_note=note)


def format_hours(hours: float) -> str:
    if hours < 1:
        return f"{hours * 60:.0f} min"
    if hours < 48:
        return f"{hours:.1f} h"
    return f"{hours / 24:.1f} days"


# --------------------------------------------------------------- distributions
def counts(df: pd.DataFrame, column: str, order: list[str] | None = None,
           missing_label: str = "Not available") -> pd.DataFrame:
    """Counts and shares for one column, in a fixed order, with missing values labelled."""
    s = df[column].fillna(missing_label)
    vc = s.value_counts()
    if order:
        keys = [k for k in order if k in vc.index] + [k for k in vc.index if k not in order]
    else:
        keys = list(vc.index)
    out = pd.DataFrame({"label": keys, "tickets": [int(vc[k]) for k in keys]})
    out["share"] = out["tickets"] / max(len(df), 1)
    return out


def category_counts(df):
    """Categories sorted by number of tickets (largest first); 'Not available' last."""
    out = counts(df, "predicted_category")
    known = out[out["label"] != "Not available"].sort_values("tickets", ascending=False,
                                                              kind="stable")
    return pd.concat([known, out[out["label"] == "Not available"]], ignore_index=True)


def priority_counts(df):
    return counts(df, "priority", LEVELS)


def tone_counts(df):
    return counts(df, "tone", TONES)


def status_counts(df):
    return counts(df, "status", STATUSES, missing_label="Not provided")


def category_priority(df: pd.DataFrame) -> pd.DataFrame:
    """Tickets per category split by priority (rows: category, columns: Low..Critical)."""
    d = df.dropna(subset=["predicted_category", "priority"])
    tab = pd.crosstab(d["predicted_category"], d["priority"])
    tab = tab.reindex(columns=LEVELS, fill_value=0)
    order = [c for c in CATEGORIES if c in tab.index]
    return tab.reindex(order)


# ------------------------------------------------------------------ over time
def volume_over_time(df: pd.DataFrame) -> tuple[pd.DataFrame, str, int]:
    """Ticket counts per day or week, flagging incomplete first/last periods.

    Returns (frame with period, tickets, is_partial; 'day'|'week'; tickets without a date).
    A week is partial when the data starts after its first day or ends before its last day,
    so a low count there is not mistaken for a real drop.
    """
    dated = df.dropna(subset=["created_at"])
    missing = len(df) - len(dated)
    if dated.empty:
        return pd.DataFrame(columns=["period", "tickets", "is_partial"]), "day", missing
    first, last = dated["created_at"].min(), dated["created_at"].max()
    span = (last - first).days
    freq, unit = ("W-MON", "week") if span > 62 else ("D", "day")
    s = dated.set_index("created_at").resample(freq, label="left", closed="left").size()
    out = pd.DataFrame({"period": s.index, "tickets": s.values.astype(int)})
    if unit == "day":
        out["is_partial"] = False  # each day is counted whole
    else:
        first_day = first.normalize()
        end_of_data = last.normalize() + pd.Timedelta(days=1)  # midnight after the last day
        out["is_partial"] = (out["period"] < first_day) | \
                            (out["period"] + pd.Timedelta(days=7) > end_of_data)
    return out, unit, missing


# ---------------------------------------------------------------- top phrases
# Greetings and sign-offs say nothing about the problem, so phrases using them are skipped.
COURTESY_WORDS = {"hi", "hello", "hey", "dear", "thanks", "thank", "regards", "kind", "hope",
                  "doing", "advance", "let", "know", "appreciate", "looking", "forward",
                  "advise", "morning", "good", "team", "reply", "help", "please"}
# A phrase made ONLY of these words carries no topic ("does not", "order number").
GENERIC_WORDS = {"does", "did", "do", "not", "no", "order", "id", "reference", "number",
                 "times", "want", "get", "got", "would", "like", "need", "just", "also"}
def top_phrases(df: pd.DataFrame, n: int = 10, min_tickets: int = 3) -> pd.DataFrame:
    """Most common 2–3 word phrases (in how many tickets they appear) after cleaning."""
    texts = clean_series(df["message"]).tolist()
    texts = [t for t in texts if t]
    if len(texts) < min_tickets:
        return pd.DataFrame(columns=["phrase", "tickets", "share"])
    vec = CountVectorizer(ngram_range=(2, 3), binary=True, min_df=min_tickets,
                          token_pattern=r"(?u)\b[a-z][a-z_]+\b")
    try:
        X = vec.fit_transform(texts)
    except ValueError:  # no phrase appears often enough
        return pd.DataFrame(columns=["phrase", "tickets", "share"])
    names = vec.get_feature_names_out()
    X = X.tocsc()
    freq = pd.Series(X.sum(axis=0).A1, index=names)
    usable = [p for p in names
              if not any(w in PLACEHOLDERS or w in COURTESY_WORDS for w in p.split())
              and not all(w in GENERIC_WORDS for w in p.split())]
    if not usable:
        return pd.DataFrame(columns=["phrase", "tickets", "share"])
    col = {p: i for i, p in enumerate(names)}
    tickets_of = lambda p: set(X[:, col[p]].indices)  # noqa: E731
    # most frequent first; on ties the longer phrase first
    order = sorted(usable, key=lambda p: (-freq[p], -len(p.split()), p))
    keep, kept_sets = [], []
    for phrase in order:
        docs = tickets_of(phrase)
        # skip pieces of the same sentence: phrases found in (almost) the same tickets
        if any(len(docs & k) / len(docs | k) > 0.8 for k in kept_sets):
            continue
        keep.append(phrase)
        kept_sets.append(docs)
        if len(keep) == n:
            break
    out = pd.DataFrame({"phrase": keep, "tickets": [int(freq[k]) for k in keep]})
    out["share"] = out["tickets"] / len(texts)
    return out


# ------------------------------------------------------------- departments
def department_table(df: pd.DataFrame) -> pd.DataFrame | None:
    if "department" not in df or df["department"].isna().all():
        return None
    rows = []
    for dept, g in df.dropna(subset=["department"]).groupby("department"):
        res, _ = resolution_stats(g)
        rows.append({"department": dept, "tickets": len(g),
                     "high_or_critical_share": float(g["priority"].isin(["High", "Critical"]).mean()),
                     "open": int(g["status"].isin(OPEN_STATUSES).sum()),
                     "median_resolution_hours": res.median_hours if res else None,
                     "resolved_with_dates": res.tickets_used if res else 0})
    return pd.DataFrame(rows).sort_values("tickets", ascending=False).reset_index(drop=True)


# ------------------------------------------------------- plain-English lines
def _pct(x: float) -> str:
    return f"{x:.0%}"


def summary_category(cat: pd.DataFrame, total: int) -> str:
    c = cat[cat["label"] != "Not available"]
    if c.empty:
        return "No category predictions are available for these tickets."
    top = c.iloc[0]
    line = (f"**{top['label']}** is the most common predicted category "
            f"({top['tickets']:,} tickets, {_pct(top['share'])}).")
    if len(c) > 1:
        line += f" Next is {c.iloc[1]['label']} ({_pct(c.iloc[1]['share'])})."
    return line + " These are model predictions, which can be wrong."


def summary_priority(pr: pd.DataFrame, total: int) -> str:
    get = dict(zip(pr["label"], pr["tickets"]))
    hc = get.get("High", 0) + get.get("Critical", 0)
    line = f"{hc:,} of {total:,} tickets ({_pct(hc / max(total, 1))}) are High or Critical."
    if get.get("Critical"):
        line += f" {get['Critical']:,} are Critical and should be checked first."
    return line


def summary_tone(tn: pd.DataFrame, total: int) -> str:
    get = dict(zip(tn["label"], tn["tickets"]))
    if "Not available" in get and len(get) == 1:
        return "Tone of wording is unavailable (the vaderSentiment package is not installed)."
    neg = get.get("Negative", 0)
    return (f"{_pct(neg / max(total, 1))} of messages use negative wording. Tone is a weak "
            "signal on support tickets — many real problems are described calmly.")


def summary_volume(vol: pd.DataFrame, unit: str) -> str:
    if vol.empty:
        return "No ticket dates are available, so volume over time can't be shown."
    full = vol[~vol["is_partial"]] if "is_partial" in vol else vol
    if full.empty:
        return f"The data covers less than one full {unit}, so trends can't be compared yet."
    peak = full.loc[full["tickets"].idxmax()]
    label = peak["period"].strftime("%d %b %Y")
    text = (f"The busiest {unit} was the {unit} of {label} with {int(peak['tickets']):,} "
            f"tickets, against an average of {full['tickets'].mean():.0f} per full {unit}.")
    partial = len(vol) - len(full)
    if partial:
        text += (f" {partial} incomplete {unit}(s) at the start or end of the data are shown "
                 "as hollow points and left out of these figures.")
    return text
