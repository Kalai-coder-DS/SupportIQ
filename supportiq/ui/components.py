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
    "template": "Template — not AI",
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
    "Negative": ("The message uses negative or upset wording.",
                 "Acknowledge the problem first, then explain what will happen next. A negative "
                 "tone on its own does not make a ticket urgent."),
    "Neutral": ("The wording is neither clearly positive nor negative. The customer may still "
                "be describing a real problem.",
                "Answer the question clearly. A calm message can still describe a serious "
                "problem, so read it in full."),
    "Positive": ("The message uses positive or friendly wording — for example thanks or "
                 "praise. Polite complaints can also score here.",
                 "Thank them, and pass any praise on to the team mentioned."),
}


def sentiment_check_summary() -> str | None:
    """One sentence with the measured agreement, if the sentiment check has been run."""
    import json

    from supportiq import config
    try:
        r = json.loads((config.ARTIFACTS_DIR / "sentiment_eval.json").read_text("utf-8"))
        w = r["with_domain_words"]
    except (OSError, ValueError, KeyError):
        return None
    text = (f"On {w['n']} hand-labelled tickets this agreed with a person "
            f"{w['agreement']:.0%} of the time")
    b = w.get("baseline_always_most_common")
    if b:
        text += (f" — less than simply answering '{b['label']}' every time "
                 f"({b['agreement']:.0%})" if b["agreement"] > w["agreement"]
                 else f" (always answering '{b['label']}' would agree {b['agreement']:.0%})")
    return text + "."


def sentiment_view(result, unavailable_message: str | None = None) -> None:
    """Show the rule-based tone-of-wording result with its reasons and limits."""
    st.markdown(badge("rule") + " VADER word list and rules — not machine learning",
                unsafe_allow_html=True)
    st.caption("This measures the **emotional wording** of the message, not whether something "
               "went wrong. Many customers describe serious problems calmly, so use it as a "
               "hint about mood only — never to decide urgency.")
    if unavailable_message:
        st.warning(unavailable_message)
        return
    if result.is_empty:
        st.warning("There are no words to judge the tone of this message.")
        return
    c1, c2 = st.columns([2, 1])
    c1.metric("Tone of wording", result.label)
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
    measured = sentiment_check_summary()
    st.caption("Tone detection is approximate: it misses sarcasm, and polite complaints can "
               "read as neutral or even positive." + (f" {measured}" if measured else ""))


PRIORITY_TEXT = {
    "Critical": ("This ticket needs attention immediately.",
                 "Escalate to a senior agent now. For a possible security or fraud problem, "
                 "secure the account or block the payment first, then reply."),
    "High": ("This ticket should be handled ahead of normal tickets.",
             "Pick it up soon, check the details mentioned, and give the customer a clear "
             "update on what happens next."),
    "Medium": ("Something has gone wrong, but it is not urgent.",
               "Handle it in the normal queue and resolve the problem described."),
    "Low": ("A question or request — nothing seems to have gone wrong.",
            "Answer it when time allows."),
}


def priority_view(result) -> None:
    """Show the rule-based priority, every factor that counted, and its limits."""
    st.markdown(badge("rule") + " Points system with fixed, readable rules — not machine "
                "learning", unsafe_allow_html=True)
    if result.is_empty:
        st.warning("There is no text to assess.")
        return
    c1, c2 = st.columns([2, 1])
    c1.metric("Priority", result.level)
    c2.metric("Points", f"{result.score}",
              help="0–1 Low · 2–3 Medium · 4–5 High · 6+ Critical. A possible security or "
                   "fraud problem is always Critical.")
    meaning, next_step = PRIORITY_TEXT[result.level]
    why = []
    if result.override:
        why.append(f"**{escape_md(result.override)}** — this rule always sets Critical.")
    counted = [f for f in result.factors if f.points]
    for f in counted:
        why.append(f"**+{f.points} {escape_md(f.title)}** — found: “{escape_md(f.evidence)}”")
    if not counted and not result.override:
        why.append("No problem signals were found (money, service not working, repeated "
                   "contact, urgency, deadlines or long waits).")
    for note in result.notes:
        why.append(escape_md(note))
    if not result.tone_checked:
        why.append("Tone of wording was not checked, so it added no points.")
    explain(meaning, why, next_step)
    st.caption("Rules can miss problems described in unusual words, and they don't know your "
               "business policies. Always read the ticket before acting on its priority.")


def suggested_reply_section(message: str, category: str | None, priority: str | None,
                            tone: str | None, key_prefix: str, on_save_note=None) -> None:
    """Draft a reply on request. Never sends anything; the agent edits and sends it."""
    import hashlib

    from supportiq.ai import suggest

    configured, status = suggest.ai_status()
    if configured:
        st.caption(f"AI service: **{escape_md(status)}**. When you click the button, the "
                   "message is sent to this service with emails, phone and card numbers "
                   "masked. Customer and ticket IDs are not sent.")
    else:
        st.caption(f"AI drafting is off — {escape_md(status)} A rule-based template will be "
                   "used instead. See *About → AI replies* to switch it on.")

    fingerprint = hashlib.sha256(f"{message}|{category}|{priority}|{tone}".encode()).hexdigest()
    state_key = f"{key_prefix}_reply"
    stored = st.session_state.get(state_key)
    if stored and stored["fp"] != fingerprint:
        stored = None
    label = "Draft a reply with AI" if configured else "Create a reply template"
    if st.button(label, key=f"{key_prefix}_draft"):
        with st.spinner("Drafting…"):
            result = suggest.suggest_reply(message, category, priority, tone, use_ai=configured)
        stored = {"fp": fingerprint, "result": result}
        st.session_state[state_key] = stored
        st.session_state[f"{key_prefix}_reply_text"] = result.text
    if not stored:
        return

    r = stored["result"]
    st.markdown(badge("ai" if r.source == "ai" else "template"), unsafe_allow_html=True)
    if r.source == "ai":
        st.caption(escape_md(r.note or "") + (f" · {r.redacted_items} personal-data item(s) "
                   "masked before sending" if r.redacted_items else ""))
    elif configured:
        st.warning(escape_md(r.note or "The AI service could not be used."))
    if r.warnings:
        st.warning("**Check before sending:** " + " ".join(escape_md(w) for w in r.warnings))
    edited = st.text_area("Suggested reply (edit freely — nothing is sent automatically)",
                          key=f"{key_prefix}_reply_text", height=230)
    explain("A starting point for your reply, written for this ticket."
            if r.source == "ai" else "A fixed starting point for this kind of ticket.",
            ["Text in [square brackets] marks facts you need to fill in, such as an order "
             "status or a refund timeline.",
             "It was told not to promise refunds, dates or actions that haven't been "
             "confirmed — but it can still make mistakes."],
            "Check every fact, fill in the brackets, then copy the reply into your email or "
            "helpdesk tool yourself.")
    if on_save_note is not None and st.button("Save this draft as an internal note",
                                              key=f"{key_prefix}_save_note"):
        on_save_note(edited)


def ticket_filters(df, key_prefix: str):
    """One row of filters above the charts. Returns (filtered df, description, undated_excluded)."""
    import datetime as dt

    from supportiq.analytics import metrics as M
    from supportiq.data.schema import STATUSES
    from supportiq.priority.rules import LEVELS

    dated = df["created_at"].dropna()
    with st.container(border=True):
        c1, c2, c3, c4, c5 = st.columns([1.4, 1.2, 1, 1, 1])
        date_range = None
        if not dated.empty:
            lo, hi = dated.min().date(), dated.max().date()
            date_range = c1.date_input("Ticket date", value=(lo, hi), min_value=lo,
                                       max_value=max(hi, dt.date.today()), key=f"{key_prefix}_dates")
        else:
            c1.caption("No ticket dates in this data, so there is no date filter.")
        cats = c2.multiselect("Predicted category", sorted(df["predicted_category"].dropna().unique()),
                              key=f"{key_prefix}_cats")
        pris = c3.multiselect("Priority", [p for p in LEVELS if p in set(df["priority"])],
                              key=f"{key_prefix}_pris")
        stats = c4.multiselect("Status", STATUSES + ["Not provided"], key=f"{key_prefix}_stats")
        chans = c5.multiselect("Channel", sorted(df["channel"].dropna().unique()),
                               key=f"{key_prefix}_chans")
    d_from = d_to = None
    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        d_from, d_to = date_range
        if (d_from, d_to) == (dated.min().date(), dated.max().date()):
            d_from = d_to = None  # full range selected: keep undated tickets too
    out = M.filter_tickets(df, d_from, d_to, cats, pris, stats, chans)
    parts = []
    if d_from:
        parts.append(f"dates {d_from:%d %b %Y}–{d_to:%d %b %Y}")
    for name, vals in (("category", cats), ("priority", pris), ("status", stats),
                       ("channel", chans)):
        if vals:
            parts.append(f"{name}: {', '.join(vals)}")
    undated = int(df["created_at"].isna().sum()) if d_from else 0
    return out, ("; ".join(parts) or "none"), undated


def steps(labels: list[str], done: int = 0, current: int | None = None) -> None:
    """A row of numbered step pills. ``done`` steps get a tick; ``current`` is highlighted."""
    parts = []
    for i, label in enumerate(labels):
        cls = "done" if i < done else ("now" if i == current else "")
        mark = "✓" if i < done else str(i + 1)
        parts.append(f'<span class="siq-pill {cls}">{mark} · {html.escape(label)}</span>')
    st.markdown(f'<div class="siq-step-row">{"".join(parts)}</div>', unsafe_allow_html=True)


def empty_state(title: str, body: str) -> None:
    """Friendly message for a page or section with nothing to show yet."""
    st.markdown(f'<div class="siq-card"><h4>{html.escape(title)}</h4>'
                f'<p>{html.escape(body)}</p></div>', unsafe_allow_html=True)


def badge_legend() -> None:
    """Explain the source badges used on every result."""
    rows = [("ml", "Learned from labelled example tickets and measured on held-out data."),
            ("rule", "Fixed, readable rules — you can see exactly why."),
            ("stat", "Counts and averages calculated from your tickets."),
            ("ai", "A draft written by an AI service for a person to check and edit."),
            ("template", "A fixed reply template used when AI is off."),
            ("synthetic", "Made-up data used only for demonstration.")]
    for kind, text in rows:
        st.markdown(f"{badge(kind)} {html.escape(text)}", unsafe_allow_html=True)


def page_link(page: str, label: str, icon: str | None = None, container=None) -> None:
    """st.page_link that never breaks the page (falls back to plain text if the page
    isn't registered, e.g. when a page is run on its own in tests)."""
    target = container or st
    try:
        target.page_link(page, label=label, icon=icon)
    except Exception:  # StreamlitAPIException / page-not-found, depending on version
        target.markdown(f"→ **{escape_md(label)}** (use the menu on the left)")
