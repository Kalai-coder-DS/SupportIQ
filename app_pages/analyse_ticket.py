import streamlit as st

from supportiq import config
from supportiq.models.classifier import ModelUnavailableError, load_metrics, predict
from supportiq.nlp.preprocessing import extract_info, preprocess
from supportiq.priority.rules import score_priority
from supportiq.sentiment import vader
from supportiq.ui import components as ui

ui.page_header("Analyse Ticket",
               "Paste a customer message to see how SupportIQ reads it, what kind of problem it is "
               "about, the tone of its wording, how urgent it looks, and a suggested reply.")

SAMPLES = {
    "Delayed paid order": "I paid for my order three days ago, but I still haven't received "
                          "it. I have contacted support twice, but nobody has responded.",
    "Double charge": "Hi team, I was charged ₹1,299 twice for order #482193. Please refund the "
                     "extra payment. Thanks.",
    "App problem": "The app is NOT working on my iPhone since the update — I get a 500 error "
                   "on the checkout page. Can't place any order!!",
}


def _use_sample(text: str) -> None:
    st.session_state["an_text"] = text
    st.session_state.pop("an_result", None)


st.markdown("**Try an example:**")
cols = st.columns(len(SAMPLES))
for col, (label, text) in zip(cols, SAMPLES.items()):
    col.button(label, on_click=_use_sample, args=(text,), key=f"sample_{label}")

text = st.text_area("Customer message", key="an_text", height=130,
                    max_chars=config.MESSAGE_HARD_LIMIT,
                    placeholder="Paste or type a customer message…")
if st.button("Analyse", type="primary", key="an_go"):
    if not text.strip():
        st.error("Please enter a message to analyse.")
        st.session_state.pop("an_result", None)
    else:
        st.session_state["an_result"] = text

analysed = st.session_state.get("an_result")
if analysed is not None:
    if analysed != text:
        st.caption("The message has changed since it was analysed. Click **Analyse** to "
                   "update the results.")
    st.subheader("1. How the system reads the message")
    ui.preprocessing_view(preprocess(analysed), extract_info(analysed), key_prefix="an")

    st.subheader("2. Issue category")
    try:
        ui.category_view(predict(analysed), load_metrics())
    except ModelUnavailableError as exc:
        st.error(f"Category prediction is unavailable: {exc}")

    st.subheader("3. Tone of wording")
    tone = None
    try:
        tone_result = vader.analyse(analysed)
        tone = tone_result.compound
        ui.sentiment_view(tone_result)
    except vader.SentimentUnavailableError as exc:
        ui.sentiment_view(None, unavailable_message=str(exc))

    st.subheader("4. Priority")
    prio = score_priority(analysed, tone)
    ui.priority_view(prio)

    st.subheader("5. Suggested reply")
    try:
        category = predict(analysed).label
    except ModelUnavailableError:
        category = None
    ui.suggested_reply_section(analysed, category, prio.level,
                               tone_result.label if tone is not None else None,
                               key_prefix="an")
else:
    st.caption("Results appear here after you click **Analyse**. Messages typed here are not "
               "saved — use *Submit Ticket* to save a ticket.")
