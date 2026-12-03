"""Measure how long the main steps take on growing numbers of tickets.

Run from the project root:   python scripts/benchmark.py            (1k, 10k and 50k tickets)
                             python scripts/benchmark.py 1000 5000  (custom sizes)
Writes docs/PERFORMANCE.md. Uses synthetic tickets and a temporary database; nothing you
have saved is touched. Times are wall-clock seconds on THIS machine.
"""
from __future__ import annotations

import os
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
import sklearn  # noqa: E402

from supportiq import config  # noqa: E402
from supportiq.analytics import metrics as M  # noqa: E402
from supportiq.analytics import report as R  # noqa: E402
from supportiq.data.sample_generator import generate_tickets  # noqa: E402
from supportiq.data.validation import read_ticket_csv, validate_dataframe  # noqa: E402
from supportiq.db.repository import TicketRepository  # noqa: E402
from supportiq.models import classifier  # noqa: E402
from supportiq.nlp.preprocessing import preprocess  # noqa: E402
from supportiq.priority import rules  # noqa: E402
from supportiq.sentiment import vader  # noqa: E402

OUT = config.DOCS_DIR / "PERFORMANCE.md"


def timed(fn, *args, **kwargs):
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, time.perf_counter() - t0


def tone_analyzer():
    try:
        return vader.get_analyzer()
    except vader.SentimentUnavailableError:
        return None


def run_size(n: int, model, analyzer) -> dict:
    row: dict = {"tickets": n}
    df, row["generate"] = timed(generate_tickets, n=n, seed=7,
                                start="2025-12-01", end="2026-11-30")
    data = df.to_csv(index=False).encode("utf-8")
    row["file_mb"] = len(data) / 1024 / 1024
    def validate():
        raw, _ = read_ticket_csv(data, max_mb=200, max_rows=10**7)  # lift upload limits
        return validate_dataframe(raw, reference_time=pd.Timestamp("2026-12-01 09:00"))
    result, row["validate"] = timed(validate)
    with tempfile.TemporaryDirectory() as tmp:
        repo = TicketRepository(Path(tmp) / "bench.db").init()
        _, row["save_to_db"] = timed(repo.insert_tickets, result.valid, "live", "upload")
        tickets, row["load_from_db"] = timed(repo.list_tickets, "live", limit=None)
        _, row["ticket_list_search"] = timed(repo.list_tickets, "live", search="refund", limit=500)
    preds, row["category_model"] = timed(classifier.predict_frame, tickets, model=model)
    if analyzer is not None:
        tones, row["tone_vader"] = timed(vader.analyse_frame, tickets, analyzer=analyzer)
        tone_scores = tones["sentiment_score"].tolist()
    else:
        tones, tone_scores, row["tone_vader"] = None, None, None
    prio, row["priority_rules"] = timed(rules.score_frame, tickets, tone_scores=tone_scores)

    enriched = tickets.copy()
    enriched["predicted_category"] = preds["predicted_category"].values
    enriched["confidence"] = preds["confidence"].values
    enriched["is_uncertain"] = preds["is_uncertain"].values
    enriched["tone"] = tones["sentiment"].values if tones is not None else None
    enriched["tone_score"] = tone_scores if tone_scores is not None else float("nan")
    enriched["priority"] = prio["priority"].values
    enriched["priority_score"] = prio["priority_score"].values
    enriched["priority_reasons"] = prio["priority_reasons"].values
    for c in ("created_at", "resolved_at"):
        enriched[c] = pd.to_datetime(enriched[c], errors="coerce", format="mixed")

    def dashboard():
        M.kpis(enriched), M.category_counts(enriched), M.priority_counts(enriched)
        M.tone_counts(enriched), M.volume_over_time(enriched), M.category_priority(enriched)
        M.department_table(enriched)
    _, row["dashboard_figures"] = timed(dashboard)
    _, row["common_phrases"] = timed(M.top_phrases, enriched)
    export, row["export_build"] = timed(R.build_export, enriched)
    problems, row["export_check"] = timed(R.validate_export, export, enriched, model)
    row["export_ok"] = not problems
    return row


def single_ticket_latency(model, analyzer, repeats: int = 50) -> dict:
    msg = ("I paid for my order three days ago, but I still haven't received it. "
           "I have contacted support twice, but nobody has responded.")
    steps = {"preprocess": lambda: preprocess(msg),
             "category": lambda: classifier.predict(msg, model),
             "priority": lambda: rules.score_priority(msg, None)}
    if analyzer is not None:
        steps["tone"] = lambda: vader.analyse(msg, analyzer)
    out = {}
    for name, fn in steps.items():
        fn()  # warm-up
        times = [timed(fn)[1] for _ in range(repeats)]
        out[name] = statistics.median(times) * 1000
    return out


def fmt(x) -> str:
    return "—" if x is None else (f"{x:.2f}" if isinstance(x, float) else str(x))


def main() -> None:
    sizes = [int(a) for a in sys.argv[1:]] or [1_000, 10_000, 50_000]
    model = classifier.load_model()
    analyzer = tone_analyzer()
    rows = []
    for n in sizes:
        print(f"Benchmarking {n:,} tickets …", flush=True)
        rows.append(run_size(n, model, analyzer))
        r = rows[-1]
        print("  " + ", ".join(f"{k} {fmt(v)}" for k, v in r.items() if k != "tickets"))
    latency = single_ticket_latency(model, analyzer)

    steps = [("generate", "Create synthetic tickets (test data only)"),
             ("validate", "Validate the CSV upload"),
             ("save_to_db", "Save to the database (one transaction)"),
             ("load_from_db", "Load all tickets from the database"),
             ("ticket_list_search", "Ticket Management search (newest 500)"),
             ("category_model", "Category predictions (ML model)"),
             ("tone_vader", "Tone of wording (VADER)"),
             ("priority_rules", "Priority (rules)"),
             ("dashboard_figures", "Dashboard figures (KPIs, counts, volume, tables)"),
             ("common_phrases", "Common phrases"),
             ("export_build", "Build the analysed CSV"),
             ("export_check", "Consistency check before download")]
    header = "| Step | " + " | ".join(f"{r['tickets']:,} tickets" for r in rows) + " |"
    lines = ["# Performance", "",
             "_Generated by `python scripts/benchmark.py`. Wall-clock seconds measured on the "
             "machine below with synthetic tickets; re-run it to measure your own machine._", "",
             f"- Measured: {pd.Timestamp.now():%Y-%m-%d %H:%M}",
             f"- Machine: {platform.system()} {platform.release()} · "
             f"{platform.processor() or platform.machine()} · {os.cpu_count()} logical CPUs",
             f"- Python {platform.python_version()} · pandas {pd.__version__} · scikit-learn "
             f"{sklearn.__version__}",
             f"- Tone of wording: {'measured' if analyzer else 'not measured (vaderSentiment not installed)'}",
             "", "## Seconds per step", "", header, "|---|" + "---|" * len(rows)]
    for key, label in steps:
        lines.append(f"| {label} | " + " | ".join(fmt(r.get(key)) for r in rows) + " |")
    lines.append("| CSV size (MB) | " + " | ".join(f"{r['file_mb']:.1f}" for r in rows) + " |")
    lines.append("| Export consistency check passed | "
                 + " | ".join("yes" if r["export_ok"] else "**no**" for r in rows) + " |")
    lines += ["", "## One ticket (median of 50 runs)", "", "| Step | Milliseconds |", "|---|---|"]
    lines += [f"| {k} | {v:.2f} |" for k, v in latency.items()]
    lines += ["", "## Notes", "",
              "- The app caches analysis results and recalculates only when tickets, the model "
              "or the tone package change, so the dashboard pays the analysis cost once.",
              "- Uploads are limited to 50,000 rows and 25 MB by default (`.env`).",
              "- Times vary between runs by roughly ±10–20%."]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved {OUT.relative_to(config.PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
