"""Reusable UI pieces. Any user-supplied text is escaped before going into HTML."""
from __future__ import annotations

import html

import streamlit as st

from supportiq.ui.text import escape_md  # noqa: F401  (re-exported for pages)

BADGES = {
    "ml": "ML model",
    "rule": "Rule-based",
    "stat": "Statistic",
    "ai": "AI suggestion — not sent",
    "synthetic": "Synthetic demo data",
}


def flash(key: str = "flash") -> None:
    """Show (once) a message stored before a rerun."""
    msg = st.session_state.pop(key, None)
    if msg:
        st.success(msg)


def badge(kind: str) -> str:
    return f'<span class="siq-badge {kind}">{html.escape(BADGES[kind])}</span>'


def page_header(title: str, subtitle: str | None = None) -> None:
    st.title(title)
    if subtitle:
        st.markdown(f'<p class="siq-muted">{html.escape(subtitle)}</p>', unsafe_allow_html=True)


def card(title: str, body: str) -> None:
    st.markdown(f'<div class="siq-card"><h4>{html.escape(title)}</h4>'
                f'<p>{html.escape(body)}</p></div>', unsafe_allow_html=True)


def flow(steps: list[str]) -> None:
    parts = []
    for i, step in enumerate(steps):
        if i:
            parts.append('<span class="siq-arrow">→</span>')
        parts.append(f'<span class="siq-step">{html.escape(step)}</span>')
    st.markdown(f'<div class="siq-flow">{"".join(parts)}</div>', unsafe_allow_html=True)


def coming_soon(phase: str, what: list[str]) -> None:
    st.info(f"This page is planned for **{phase}** and isn't built yet. Nothing on it is "
            "simulated in the meantime.")
    st.markdown("**What it will do:**")
    for item in what:
        st.markdown(f"- {item}")


def show_message(label: str, text: str, height: int = 140, key: str | None = None) -> None:
    """Display a customer's message as plain text (never rendered as Markdown/HTML)."""
    st.text_area(label, value=text, height=height, disabled=True, key=key)


def explain(meaning: str, why: str | list[str], next_step: str) -> None:
    """The three questions every important result answers."""
    st.markdown(f"**What it means:** {escape_md(meaning)}")
    if isinstance(why, list):
        st.markdown("**Why:**")
        for item in why:
            st.markdown(f"- {item}")
    else:
        st.markdown(f"**Why:** {why}")
    st.markdown(f"**What to do next:** {escape_md(next_step)}")


def preprocessing_view(result, info, key_prefix: str) -> None:
    """Show original vs processed text, what changed, every step and extracted details.

    ``result`` is a PreprocessResult and ``info`` an ExtractedInfo.
    """
    st.markdown(badge("rule") + " Fixed processing steps — no learning involved",
                unsafe_allow_html=True)
    if result.is_empty:
        st.warning("After cleaning, no meaningful words are left in this message, so it "
                   "can't be analysed reliably. Check the message or read it manually.")
    c1, c2 = st.columns(2)
    with c1:
        show_message("Original message (kept exactly as written)", result.original,
                     key=f"{key_prefix}_orig")
    with c2:
        show_message("Processed text (what the model will read)", result.clean_text or "—",
                     key=f"{key_prefix}_clean")

    placeholders = sorted({t for t in result.tokens if "_" in t})
    why = [f"{len(result.removed_stopwords)} filler word(s) removed, such as "
           f"{', '.join(escape_md(w) for w in list(dict.fromkeys(result.removed_stopwords))[:5])}."
           if result.removed_stopwords else "No filler words needed removing."]
    if result.kept_negations:
        why.append("Negation words kept on purpose: "
                   + ", ".join(f"*{escape_md(w)}*" for w in dict.fromkeys(result.kept_negations))
                   + " — they can reverse the meaning of a sentence.")
    if placeholders:
        why.append("Replaced with labels: " + ", ".join(f"`{p}`" for p in placeholders) + ".")
    explain("This shorter version keeps the words that describe the problem. The category "
            "model (Phase 5) will learn from text like this.", why,
            "Nothing — this happens automatically. If important words disappeared, tell the "
            "developer; the original message is always kept.")

    with st.expander("See every step"):
        for i, step in enumerate(result.steps, 1):
            st.markdown(f"**{i}. {escape_md(step.name)}** — {escape_md(step.explanation)}")
            st.text(step.output or "(empty)")

    st.markdown("**Details found in the message** " + badge("rule"), unsafe_allow_html=True)
    if info.is_empty():
        st.caption("No order numbers, amounts, time periods, links or personal data found.")
    else:
        rows = []
        if info.order_numbers:
            rows.append(("Order numbers", ", ".join(info.order_numbers)))
        if info.money_amounts:
            rows.append(("Money amounts", ", ".join(info.money_amounts)))
        if info.durations:
            rows.append(("Time periods mentioned", ", ".join(info.durations)))
        if info.urls:
            rows.append(("Web links", str(info.urls)))
        if info.personal_data:
            rows.append(("Possible personal data", ", ".join(info.personal_data)
                         + " (masked in the processed text)"))
        st.table({"Detail": [r[0] for r in rows], "Found": [r[1] for r in rows]})
        st.caption("Found with fixed patterns, so unusual formats can be missed.")


CATEGORY_NEXT_STEPS = {
    "Payment and Billing": "Check the payment records for this customer and confirm what was charged.",
    "Delivery and Shipping": "Check the order's shipping status and give the customer an update.",
    "Refund and Returns": "Check the return or refund status and tell the customer where it stands.",
    "Technical Issues": "Try to reproduce the problem or pass it to the technical team with the details.",
    "Account and Login": "Verify the customer's identity before making any account change.",
    "Product Complaints": "Ask for photos or details if needed, then follow the product complaint process.",
    "Subscription Issues": "Check the customer's plan and billing dates before replying.",
    "Other": "Read the message and route it to the right team.",
}


def category_view(pred, metrics: dict | None = None) -> None:
    """Show a category prediction with confidence, reasons and alternatives."""
    st.markdown(badge("ml") + " Learned from labelled example tickets", unsafe_allow_html=True)
    if pred.is_empty:
        st.warning("There are no meaningful words to classify in this message.")
        return
    c1, c2 = st.columns([2, 1])
    c1.metric("Predicted category", pred.label)
    c2.metric("Model confidence", f"{pred.confidence:.0%}")
    st.progress(min(max(pred.confidence, 0.0), 1.0))
    if pred.is_uncertain:
        st.warning("**Uncertain — please review.** The model's top choice has less than 50% "
                   "confidence, so treat it as a suggestion only.")

    why = []
    if pred.top_terms:
        why.append("Words in this message that pointed to this category: "
                   + ", ".join(f"*{escape_md(t)}*" for t, _ in pred.top_terms) + ".")
    else:
        why.append("No single word stood out; the decision came from the message as a whole.")
    if len(pred.probabilities) > 1:
        second, p2 = pred.probabilities[1]
        why.append(f"Next most likely: **{escape_md(second)}** ({p2:.0%}).")
    explain(f"The model thinks this ticket is mainly about {pred.label.lower()}.", why,
            CATEGORY_NEXT_STEPS.get(pred.label, "Review the ticket."))

    with st.expander("All categories and how confident the model is"):
        st.dataframe({"Category": [c for c, _ in pred.probabilities],
                      "Probability": [f"{p:.1%}" for _, p in pred.probabilities]},
                     hide_index=True)
        st.caption("'Confidence' is the model's own probability estimate. It is not a "
                   "guarantee: the model can be confidently wrong.")
    if metrics:
        t, h = metrics.get("test", {}), metrics.get("handwritten_check")
        msg = (f"How reliable is this? On held-out synthetic tickets the model was right "
               f"{t.get('accuracy', 0):.0%} of the time")
        if h:
            msg += (f"; on {h['n']} hand-written, more realistic tickets it was right "
                    f"{h['accuracy']:.0%} of the time")
        st.caption(msg + ". Expect lower accuracy on real customer messages.")


SENTIMENT_TEXT = {
    "Negative": ("The customer sounds unhappy, or is describing something that went wrong.",
                 "Acknowledge the problem first, then explain what will happen next. A negative "
                 "tone on its own does not make a ticket urgent."),
    "Neutral": ("No strong feeling either way — usually a question or a request.",
                "Answer the question clearly. A calm message can still describe a serious "
                "problem, so read it in full."),
    "Positive": ("The customer sounds pleased — for example thanking the team.",
                 "Thank them, and pass any praise on to the team mentioned."),
}


def sentiment_view(result, unavailable_message: str | None = None) -> None:
    """Show a rule-based sentiment result with its reasons."""
    st.markdown(badge("rule") + " VADER word list and rules — not machine learning",
                unsafe_allow_html=True)
    if unavailable_message:
        st.warning(unavailable_message)
        return
    if result.is_empty:
        st.warning("There are no words to judge the tone of this message.")
        return
    c1, c2 = st.columns([2, 1])
    c1.metric("Sentiment", result.label)
    c2.metric("Score (−1 to +1)", f"{result.compound:+.2f}",
              help="VADER's 'compound' score. Above +0.05 is positive, below −0.05 is negative.")
    meaning, next_step = SENTIMENT_TEXT[result.label]
    why = []
    if result.drivers:
        parts = []
        for word, score, negated in result.drivers[:6]:
            effect = "positive" if score > 0 else "negative"
            if negated:
                effect = f"{effect}, but after a 'not'-type word, so its effect is reversed"
            parts.append(f"*{escape_md(word)}* ({effect})")
        why.append("Words with a known tone: " + "; ".join(parts) + ".")
    else:
        why.append("None of the words are in VADER's word list, so the message reads as "
                   "neutral.")
    why.append("VADER also counts exclamation marks, CAPITALS and words like 'very'.")
    if result.domain_words_used:
        why.append("Includes SupportIQ's support-specific words: "
                   + ", ".join(f"*{escape_md(w)}*" for w in result.domain_words_used) + ".")
    explain(meaning, why, next_step)
    st.caption("Tone detection is approximate: it can miss sarcasm, and polite complaints can "
               "read as neutral or even positive.")
