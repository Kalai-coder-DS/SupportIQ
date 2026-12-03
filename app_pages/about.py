import json

import pandas as pd
import streamlit as st

from supportiq import config
from supportiq.models.classifier import load_metrics
from supportiq.ui import components as ui

ui.page_header("About SupportIQ",
               "An AI-powered customer support and ticket intelligence platform — a portfolio "
               "project built with Python, pandas, scikit-learn and Streamlit.")


def _per_class(block):
    return pd.DataFrame([{"Category": k, "Precision": f"{v['precision']:.2f}",
                          "Recall": f"{v['recall']:.2f}", "F1": f"{v['f1']:.2f}",
                          "Tickets": v["support"]} for k, v in block["per_class"].items()])


def _confusion(block):
    labels = block["labels"]
    return pd.DataFrame(block["confusion_matrix"], index=[f"Actual: {x}" for x in labels],
                        columns=labels)


def _model_section() -> None:
    m = load_metrics()
    if not m:
        st.info("No model metrics found yet. Train the model with "
                "`python scripts/train_model.py`.")
        return
    st.caption("Every number here is read from artifacts/category_metrics.json, written "
               "when the model was trained.")
    d, t, h = m["data"], m["test"], m.get("handwritten_check")
    k1, k2, k3 = st.columns(3)
    k1.metric("Test accuracy (synthetic)", f"{t['accuracy']:.1%}")
    k2.metric("Test macro-F1 (synthetic)", f"{t['macro_f1']:.1%}")
    if h:
        k3.metric(f"Accuracy on {h['n']} hand-written tickets", f"{h['accuracy']:.1%}",
                  delta=f"{(h['accuracy'] - t['accuracy']) * 100:.1f} points vs test")
    st.markdown(
        f"**Model:** {m['model_name']} · trained {m['trained_at']} · scikit-learn "
        f"{m['environment']['scikit_learn']}  \n"
        f"**Data:** {d['rows_usable']:,} synthetic tickets; {d['duplicates_removed_before_split']} "
        f"duplicates removed **before** splitting; {d['train_rows']:,} for training, "
        f"{d['test_rows']:,} held out for testing (overlap between them: {m['train_test_overlap']}). "
        "Input: message text only.")

    st.markdown("#### Model comparison")
    cmp = pd.DataFrame(m["cv_comparison"])
    cmp["Macro-F1"] = cmp.apply(lambda r: f"{r.cv_macro_f1_mean:.3f} ± {r.cv_macro_f1_std:.3f}",
                                axis=1)
    cmp["Accuracy"] = cmp["cv_accuracy_mean"].map("{:.3f}".format)
    st.dataframe(cmp[["model", "Macro-F1", "Accuracy", "seconds"]].rename(
        columns={"model": "Model", "seconds": "Time (s)"}), hide_index=True)
    st.caption("5-fold cross-validation on the training data only. The top models are within "
               "about one standard deviation of each other, so the ranking among them is not "
               "meaningful — any of them would do. The baseline shows the score you'd get by "
               "always guessing the most common category.")

    st.markdown("#### Test set results (synthetic)")
    st.dataframe(_per_class(t), hide_index=True)
    st.markdown("**Confusion matrix** — rows are the true category, columns the prediction. "
                "Numbers off the diagonal are mistakes.")
    st.dataframe(_confusion(t))
    st.markdown("#### Hand-written check")
    if not h:
        st.info("The hand-written evaluation file was not found when the model was trained.")
    else:
        st.markdown(f"{h['n']} tickets written separately in a messier, more realistic style "
                    "and **never used for training or model selection**. With only "
                    f"{h['n']} tickets, each one changes accuracy by about "
                    f"{100 / h['n']:.0f} points, so treat this as a rough estimate.")
        st.dataframe(_per_class(h), hide_index=True)
        st.dataframe(_confusion(h))
    st.markdown("#### How it was evaluated")
    st.markdown(
        "1. Messages were cleaned (Phase 4) and **duplicates removed before splitting**, so "
        "no message appears in both training and test data.\n"
        "2. **Stratified 80/20 split** with a fixed seed: each category keeps the same share in "
        "both parts. The test part was used **once**, at the end.\n"
        "3. Six candidates were compared with **5-fold cross-validation** on the training part, "
        "using **macro-F1**.\n"
        "4. The winner was retrained on all training data. Linear SVMs were **calibrated** so "
        "they output probabilities.\n"
        "5. A separate **hand-written set** checks how the model copes with realistic text.\n\n"
        "**Why not just accuracy?** The categories are imbalanced (the largest is about 6× the "
        "smallest). A model that ignored small categories like *Other* could still score high "
        "accuracy. Macro-F1 averages the score of every category equally, so weak small "
        "categories pull it down.")
    if "confidence" in t:
        c = t["confidence"]
        lines = [f"**Confidence threshold:** predictions under {c['threshold']:.0%} are shown "
                 f"as *uncertain*. Test set: {c['share_flagged_uncertain']:.1%} flagged."]
        if h and "confidence" in h:
            hc = h["confidence"]
            lines.append(f"Hand-written: {hc['share_flagged_uncertain']:.0%} flagged; accuracy "
                         f"{hc['accuracy_when_confident']:.0%} when confident vs "
                         f"{hc['accuracy_when_uncertain']:.0%} when uncertain. Some wrong "
                         "answers still had high confidence.")
        st.markdown("  \n".join(lines))


def _sentiment_section() -> None:
    st.subheader("Tone of wording (rule-based sentiment)")
    path = config.ARTIFACTS_DIR / "sentiment_eval.json"
    st.markdown("Sentiment uses **VADER**, a published word list (about 7,500 words with "
                "hand-assigned scores) plus rules for negation, CAPITALS and '!!!'. It was not "
                "trained on support tickets and is not machine learning. SupportIQ adds "
                "a few support-specific words it lacks, such as *delayed*, *crashes* and "
                "*defective*, without changing any of VADER's own scores.")
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        st.info("No sentiment check has been run yet. Run "
                "`python scripts/evaluate_sentiment.py` to compare VADER with hand labels.")
        return
    w, v = report["with_domain_words"], report["vader_only"]
    s1, s2, s3 = st.columns(3)
    s1.metric("Agreement with hand labels (app setting)", f"{w['agreement']:.0%}")
    s2.metric("VADER alone", f"{v['agreement']:.0%}")
    b = w.get("baseline_always_most_common")
    if b:
        s3.metric(f"Always answering '{b['label']}'", f"{b['agreement']:.0%}")
        if b["agreement"] > w["agreement"]:
            st.warning("On these tickets VADER agrees with a person **less often than simply "
                       f"answering '{b['label']}' every time**. VADER measures emotional "
                       "wording, but most support tickets describe a problem calmly. That is "
                       "why the app calls it *tone of wording* and why priority does not "
                       "depend on it.")
    else:
        s3.caption("Re-run `python scripts/evaluate_sentiment.py` to add the 'always the most "
                   "common label' comparison.")
    st.caption(f"{w['n']} hand-written tickets labelled by one person: "
               f"{report['label_distribution']}. With so few tickets, and only one positive "
               "example, treat this as a rough indication.")
    st.dataframe([{"Hand label": k, "Tickets": x["tickets"],
                   "Agreement": "n/a" if x["agreement"] is None else f"{x['agreement']:.0%}"}
                  for k, x in w["per_class"].items()], hide_index=True)


def _priority_section() -> None:
    st.subheader("Priority (rule-based)")
    from supportiq.priority import rules as prules
    st.markdown("Priority is a **points system**. Each rule below adds points when the message "
                "contains that kind of problem; the evidence words are shown with every result. "
                "0–1 Low · 2–3 Medium · 4–5 High · 6+ Critical, and a possible security or "
                f"fraud problem is always Critical. Very negative wording adds at most "
                f"{prules.TONE_POINTS} point.")
    st.dataframe([{"Rule": title, "Points": pts, "Meaning": why}
                  for _, title, pts, why, _ in prules.RULES]
                 + [{"Rule": "Waiting a long time", "Points": 1,
                     "Meaning": "A wait of three days or more is mentioned."},
                    {"Rule": "Strongly negative wording", "Points": prules.TONE_POINTS,
                     "Meaning": f"Tone score of {prules.TONE_THRESHOLD} or lower."}],
                 hide_index=True)
    try:
        r = json.loads((config.ARTIFACTS_DIR / "priority_eval.json").read_text("utf-8"))
        e = r["evaluation"]
    except (OSError, ValueError, KeyError):
        st.info("Run `python scripts/evaluate_priority.py` to compare the rules with hand "
                "labels.")
        return
    p1, p2, p3 = st.columns(3)
    p1.metric("Exact agreement with hand labels", f"{e['exact_agreement']:.0%}")
    p2.metric("Within one level", f"{e['within_one_level']:.0%}")
    b = e["baseline_always_most_common"]
    p3.metric(f"Always answering '{b['label']}'", f"{b['agreement']:.0%}")
    st.caption(f"Critical tickets found: {e['critical_found']}. Rated lower than the hand label: "
               f"{e['rated_lower_than_hand']}; higher: {e['rated_higher_than_hand']}. "
               + r["note"])


def _ai_section() -> None:
    st.subheader("AI replies (optional)")
    from supportiq.ai import suggest
    configured, status = suggest.ai_status()
    if configured:
        st.success(f"AI drafting is **on**: {status}.")
    else:
        st.info(f"AI drafting is **off**. {status} Replies use rule-based templates instead.")
    st.markdown(
        "**How to switch it on:** copy `.env.example` to `.env` in the project folder, set "
        "`SUPPORTIQ_LLM_PROVIDER` (`anthropic` or `openai`), `SUPPORTIQ_LLM_API_KEY` and, for "
        "OpenAI-compatible services, `SUPPORTIQ_LLM_MODEL`. Restart the app. The key stays in "
        "your `.env` file, which is never uploaded to GitHub.\n\n"
        "**Safeguards:**\n"
        "- Nothing is sent until an agent clicks *Draft a reply*. Drafts are **never sent to "
        "customers** automatically.\n"
        "- Emails, phone numbers and card numbers are masked first; customer and ticket IDs "
        "are not sent.\n"
        "- The AI is told not to promise refunds, dates, amounts or actions, and to use "
        "[placeholders] for facts it doesn't have.\n"
        "- Every draft is checked by fixed rules for risky promises (\"we have refunded\", "
        "\"within 3 days\", money amounts, requests for card numbers) and the agent is warned.\n"
        "- If the service is down, slow or misconfigured, a template is used and the reason "
        "is shown.")


def _overview() -> None:
    st.subheader("Honest by design")
    st.markdown("Every result in SupportIQ is labelled with where it came from:")
    ui.badge_legend()
    st.subheader("Build progress")
    st.table({
        "Phase": ["1 Plan", "2 Data & validation", "3 Storage & ticket management",
                  "4 Text preprocessing", "5 Category model", "6 Sentiment", "7 Priority",
                  "8 AI replies", "9 Dashboard & reports", "10 UI polish", "11 Testing",
                  "12 Docs & deployment"],
        "Status": ["Done"] * 10 + ["Planned", "Planned"],
    })
    st.subheader("About the demo data")
    st.markdown("The demo workspace holds 3,000 **synthetic** tickets generated by a program. "
                "They do not come from, or represent, any real business or customer. Patterns "
                "in them (volumes, resolution times) are assumptions built into the generator.")


st.caption("The *Overview* tab is for everyone. The other tabs are **technical insights** for "
           "readers who want the details behind each part of the analysis.")
t_over, t_model, t_tone, t_prio, t_ai = st.tabs(
    ["Overview", "Category model", "Tone of wording", "Priority rules", "AI replies"])
with t_over:
    _overview()
with t_model:
    _model_section()
with t_tone:
    _sentiment_section()
with t_prio:
    _priority_section()
with t_ai:
    _ai_section()
