"""Exports: analysed tickets as CSV, and a summary report (Markdown and HTML)."""
from __future__ import annotations

import html
import random

import pandas as pd

from supportiq.analytics import metrics as M
from supportiq.models import classifier
from supportiq.priority import rules

EXPORT_COLUMNS = [
    "ticket_id", "customer_id", "subject", "message", "channel", "department", "created_at",
    "status", "resolved_at", "category_label", "predicted_category", "confidence",
    "is_uncertain", "tone", "tone_score", "priority", "priority_score", "priority_reasons"]
COLUMN_NOTES = {
    "category_label": "Known category supplied with the data (not a prediction)",
    "predicted_category": "ML model prediction",
    "confidence": "ML model's probability for its prediction (0-1)",
    "is_uncertain": "True when confidence is below 0.5",
    "tone": "Rule-based tone of wording (VADER)",
    "tone_score": "VADER compound score (-1 to +1)",
    "priority": "Rule-based priority",
    "priority_score": "Priority points",
    "priority_reasons": "Rules that added points",
}


def build_export(enriched: pd.DataFrame) -> pd.DataFrame:
    df = enriched.copy()
    if "category_label" not in df and "category" in df:
        df = df.rename(columns={"category": "category_label"})
    if "priority_reasons" not in df:  # older callers: work them out from the messages
        df["priority_reasons"] = [
            rules.reasons_text(rules.score_priority(msg, None if pd.isna(t) else t))
            for msg, t in zip(df["message"], df["tone_score"])]
    for col in ("created_at", "resolved_at"):
        df[col] = pd.to_datetime(df[col], errors="coerce").dt.strftime("%Y-%m-%d %H:%M:%S")
    df["confidence"] = df["confidence"].round(4)
    df["tone_score"] = df["tone_score"].round(4)
    return df[[c for c in EXPORT_COLUMNS if c in df.columns]].reset_index(drop=True)


def validate_export(export: pd.DataFrame, source: pd.DataFrame, model=None,
                    sample_size: int = 25, seed: int = 0) -> list[str]:
    """Return a list of problems (empty = export is consistent with the source tickets).

    Checks row count, unique IDs, the same set of IDs, unchanged messages, and — for a
    random sample — that category and priority recomputed from the message match the row.
    """
    problems = []
    if len(export) != len(source):
        problems.append(f"Row count differs: export {len(export)}, selection {len(source)}.")
    if not export["ticket_id"].is_unique:
        problems.append("Ticket IDs are not unique in the export.")
    if set(export["ticket_id"]) != set(source["ticket_id"]):
        problems.append("The export does not contain exactly the selected ticket IDs.")
    if problems:
        return problems
    src = source.set_index("ticket_id")
    exp = export.set_index("ticket_id")
    if not (exp["message"] == src.loc[exp.index, "message"]).all():
        problems.append("Some messages do not match their ticket IDs.")
    ids = list(exp.index)
    random.Random(seed).shuffle(ids)
    for tid in ids[:sample_size]:
        row = exp.loc[tid]
        tone = None if pd.isna(row["tone_score"]) else float(row["tone_score"])
        recheck = rules.score_priority(row["message"], tone)
        if recheck.level != row["priority"] or (
                "priority_reasons" in exp and rules.reasons_text(recheck) != row["priority_reasons"]):
            problems.append(f"Priority for {tid} does not match its message.")
        if model is not None and isinstance(row["predicted_category"], str):
            if classifier.predict(row["message"], model).label != row["predicted_category"]:
                problems.append(f"Predicted category for {tid} does not match its message.")
    return problems


def _table_md(df: pd.DataFrame, cols: dict[str, str]) -> list[str]:
    lines = ["| " + " | ".join(cols.values()) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return lines


def summary_sections(df: pd.DataFrame) -> dict:
    k = M.kpis(df)
    vol, unit, missing = M.volume_over_time(df)
    def fmt(t):
        t = t.copy()
        t["share"] = t["share"].map("{:.0%}".format)
        return t
    return {"kpis": k, "category": fmt(M.category_counts(df)), "priority": fmt(M.priority_counts(df)),
            "tone": fmt(M.tone_counts(df)), "status": fmt(M.status_counts(df)),
            "volume_text": M.summary_volume(vol, unit), "undated": missing,
            "phrases": M.top_phrases(df)}


def summary_markdown(df: pd.DataFrame, title: str, filters_text: str, notes: list[str],
                     generated_at: str, synthetic: bool) -> str:
    s = summary_sections(df)
    k = s["kpis"]
    res = (f"{M.format_hours(k.resolution.median_hours)} median "
           f"({k.resolution_note})" if k.resolution else f"Not available — {k.resolution_note}")
    lines = [f"# {title}", "", f"Generated {generated_at}. Filters: {filters_text}.", ""]
    if synthetic:
        lines += ["> **Synthetic demo data** — generated by a program; patterns are generator "
                  "assumptions, not real customer behaviour.", ""]
    lines += ["## Key figures (statistics calculated from the tickets)", "",
              f"- Tickets: **{k.total:,}**", f"- Open: **{k.open:,}** · Resolved: **{k.resolved:,}**"
              + (f" · Status not provided: {k.status_not_provided:,}" if k.status_not_provided else ""),
              f"- High or Critical priority: **{k.high_or_critical:,}** (Critical: {k.critical:,})",
              f"- Resolution time: {res}", f"- Volume: {s['volume_text']}", ""]
    lines += ["## Predicted categories (ML model — can be wrong)", ""] + \
        _table_md(s["category"], {"label": "Category", "tickets": "Tickets", "share": "Share"})
    lines += ["", "## Priority (rule-based)", ""] + \
        _table_md(s["priority"], {"label": "Priority", "tickets": "Tickets", "share": "Share"})
    lines += ["", "## Tone of wording (rule-based, weak signal)", ""] + \
        _table_md(s["tone"], {"label": "Tone", "tickets": "Tickets", "share": "Share"})
    lines += ["", "## Status", ""] + \
        _table_md(s["status"], {"label": "Status", "tickets": "Tickets", "share": "Share"})
    if not s["phrases"].empty:
        lines += ["", "## Phrases used most often (statistic)", ""] + \
            _table_md(s["phrases"], {"phrase": "Phrase", "tickets": "Tickets"})
    lines += ["", "## How to read this report", "",
              "- *Statistics* are counts and averages calculated from the tickets.",
              "- *Predicted categories* come from a machine-learning model trained on synthetic "
              "data; see the model card for its measured accuracy.",
              "- *Priority* and *tone of wording* come from fixed, readable rules.",
              "- Resolution time uses only resolved tickets that have both dates."]
    if notes:
        lines += ["", "## Notes", ""] + [f"- {n}" for n in notes]
    return "\n".join(lines) + "\n"


def markdown_to_html(md: str, title: str) -> str:
    """Small converter for the report's own Markdown (headings, lists, tables, bold)."""
    import re

    def inline(t):
        t = html.escape(t)
        t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
        return re.sub(r"\*(.+?)\*", r"<em>\1</em>", t)

    out, in_list, in_table = [], False, False
    for line in md.splitlines():
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if set("".join(cells)) <= {"-"}:
                continue
            if not in_table:
                out.append("<table><tr>" + "".join(f"<th>{inline(c)}</th>" for c in cells) + "</tr>")
                in_table = True
            else:
                out.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in cells) + "</tr>")
            continue
        if in_table:
            out.append("</table>")
            in_table = False
        if line.startswith("- "):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{inline(line[2:])}</li>")
            continue
        if in_list:
            out.append("</ul>")
            in_list = False
        if line.startswith("# "):
            out.append(f"<h1>{inline(line[2:])}</h1>")
        elif line.startswith("## "):
            out.append(f"<h2>{inline(line[3:])}</h2>")
        elif line.startswith("> "):
            out.append(f"<blockquote>{inline(line[2:])}</blockquote>")
        elif line.strip():
            out.append(f"<p>{inline(line)}</p>")
    if in_table:
        out.append("</table>")
    if in_list:
        out.append("</ul>")
    style = ("body{font-family:system-ui,sans-serif;color:#30383A;max-width:860px;margin:32px "
             "auto;padding:0 16px;line-height:1.5}h1{font-size:1.7rem}h2{font-size:1.15rem;"
             "margin-top:1.8rem}table{border-collapse:collapse;margin:8px 0}th,td{border:1px solid"
             " #E3EAEA;padding:6px 10px;text-align:left}th{background:#EAF1F0}blockquote{"
             "background:#FDEBE6;border-left:4px solid #F28C75;margin:12px 0;padding:8px 12px}")
    return (f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>"
            f"{html.escape(title)}</title><style>{style}</style></head><body>"
            + "\n".join(out) + "</body></html>")
