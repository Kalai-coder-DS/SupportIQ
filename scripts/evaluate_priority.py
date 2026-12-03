"""Compare the rule-based priority with hand labels, and show its spread on the demo data.

Run from the project root:  python scripts/evaluate_priority.py
Writes artifacts/priority_eval.json and artifacts/priority_eval.md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from supportiq import config  # noqa: E402
from supportiq.priority import rules  # noqa: E402
from supportiq.sentiment import vader  # noqa: E402

OUT_JSON = config.ARTIFACTS_DIR / "priority_eval.json"
OUT_MD = config.ARTIFACTS_DIR / "priority_eval.md"
CAVEAT = ("One annotator, 48 tickets. The same person wrote the labels and the rules (labels "
          "first), and had read these tickets, so agreement is likely optimistic. It is a "
          "consistency check, not proof the rules suit a real support team.")


def _tones(messages) -> tuple[list, bool]:
    try:
        analyzer = vader.get_analyzer()
    except vader.SentimentUnavailableError:
        return [None] * len(messages), False
    return [vader.analyse(m, analyzer).compound for m in messages], True


def evaluate(merged: pd.DataFrame) -> dict:
    tones, tone_used = _tones(list(merged["message"]))
    results = [rules.score_priority(m, t) for m, t in zip(merged["message"], tones)]
    pred = pd.Series([r.level for r in results], index=merged.index)
    truth = merged["priority"]
    rank = {lvl: i for i, lvl in enumerate(rules.LEVELS)}
    gap = (pred.map(rank) - truth.map(rank))
    majority = truth.value_counts().idxmax()
    cm = pd.crosstab(truth, pred).reindex(index=rules.LEVELS, columns=rules.LEVELS,
                                          fill_value=0)
    per_class = {lvl: {"tickets": int((truth == lvl).sum()),
                       "agreement": (float((pred[truth == lvl] == lvl).mean())
                                     if (truth == lvl).any() else None)}
                 for lvl in rules.LEVELS}
    dis = merged.loc[pred != truth, ["ticket_id", "message"]].copy()
    dis["hand"] = truth[pred != truth]
    dis["rules"] = pred[pred != truth]
    dis["score"] = [r.score for r, ok in zip(results, pred == truth) if not ok]
    dis["factors"] = [", ".join(f.key for f in r.factors)
                      for r, ok in zip(results, pred == truth) if not ok]
    return {
        "n": int(len(merged)), "tone_used": tone_used,
        "exact_agreement": float((gap == 0).mean()),
        "within_one_level": float((gap.abs() <= 1).mean()),
        "rated_higher_than_hand": int((gap > 0).sum()),
        "rated_lower_than_hand": int((gap < 0).sum()),
        "baseline_always_most_common": {"label": majority,
                                        "agreement": float((truth == majority).mean())},
        "critical_found": f"{int(((pred == 'Critical') & (truth == 'Critical')).sum())} of "
                          f"{int((truth == 'Critical').sum())}",
        "per_class": per_class,
        "confusion_matrix": {"labels": rules.LEVELS, "rows_are": "hand label",
                             "values": cm.values.tolist()},
        "disagreements": dis.to_dict("records"),
    }


def demo_distribution() -> dict:
    df = pd.read_csv(config.SAMPLE_TICKETS_CSV, dtype=str, keep_default_na=False)
    tones, _ = _tones(list(df["message"]))
    out = rules.score_frame(df, tone_scores=tones)
    return out["priority"].value_counts().reindex(rules.LEVELS, fill_value=0).to_dict()


def main() -> None:
    tickets = pd.read_csv(config.EVAL_DIR / "handwritten_eval_set.csv", dtype=str,
                          keep_default_na=False)
    labels = pd.read_csv(config.EVAL_DIR / "priority_labels.csv", dtype=str,
                         keep_default_na=False)
    merged = tickets.merge(labels, on="ticket_id", how="inner", validate="one_to_one")
    report = {"evaluation": evaluate(merged), "demo_data_distribution": demo_distribution(),
              "note": CAVEAT}
    config.ARTIFACTS_DIR.mkdir(exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    e = report["evaluation"]
    b = e["baseline_always_most_common"]
    lines = ["# Priority check — rules vs hand labels", "", f"_{CAVEAT}_", "",
             f"Tone score used: {'yes' if e['tone_used'] else 'no (vaderSentiment not installed)'}",
             "", "| Measure | Value |", "|---|---|",
             f"| Exact agreement | {e['exact_agreement']:.1%} |",
             f"| Within one level | {e['within_one_level']:.1%} |",
             f"| Always guessing '{b['label']}' | {b['agreement']:.1%} |",
             f"| Critical tickets found | {e['critical_found']} |",
             f"| Rated higher / lower than hand label | {e['rated_higher_than_hand']} / "
             f"{e['rated_lower_than_hand']} |", "",
             "## Demo data (3,000 synthetic tickets)", "",
             " · ".join(f"{k}: {v:,}" for k, v in report["demo_data_distribution"].items()), "",
             "## Disagreements", "", "| Ticket | Hand | Rules | Score | Rules fired | Message |",
             "|---|---|---|---|---|---|"]
    for d in e["disagreements"]:
        lines.append(f"| {d['ticket_id']} | {d['hand']} | {d['rules']} | {d['score']} | "
                     f"{d['factors'] or '—'} | {d['message'].replace('|', '/')} |")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Tone used: {e['tone_used']}")
    print(f"Exact agreement {e['exact_agreement']:.1%} · within one level "
          f"{e['within_one_level']:.1%} · always '{b['label']}' {b['agreement']:.1%}")
    print(f"Critical found: {e['critical_found']} · higher/lower than hand: "
          f"{e['rated_higher_than_hand']}/{e['rated_lower_than_hand']}")
    print("Per level:", {k: (None if v['agreement'] is None else round(v['agreement'], 2))
                         for k, v in e["per_class"].items()})
    print("Demo data:", report["demo_data_distribution"])
    print(f"\n{len(e['disagreements'])} disagreements:")
    for d in e["disagreements"]:
        print(f"  {d['ticket_id']} hand={d['hand']:8s} rules={d['rules']:8s} score={d['score']} "
              f"[{d['factors'] or '-'}]  {d['message'][:60]}")
    print(f"\nSaved {OUT_JSON.relative_to(config.PROJECT_ROOT)} and "
          f"{OUT_MD.relative_to(config.PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
