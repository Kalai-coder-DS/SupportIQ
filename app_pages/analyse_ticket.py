import streamlit as st

from supportiq import config
from supportiq.models.classifier import ModelUnavailableError, load_metrics, predict
from supportiq.nlp.preprocessing import extract_info, preprocess
from supportiq.priority.rules import score_priority
from supportiq.sentiment import vader
from supportiq.ui import components as ui

ui.page_header("Analyse Ticket",
               "Paste a customer message to see what it is about, how urgent it looks, the "
               "tone of its wording, and a suggested reply.")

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


analysed = st.session_state.get("an_result")
text_now = st.session_state.get("an_text", "")
stage = 2 if analysed else (1 if text_now.strip() else 0)
ui.steps(["Enter or pick a message", "Click Analyse", "Review the results"],
         done=stage, current=stage)

st.markdown("**Try an example:**")
cols = st.columns(len(SAMPLES))
for col, (label, sample) in zip(cols, SAMPLES.items()):
    col.button(label, on_click=_use_sample, args=(sample,), key=f"sample_{label}")

text = st.text_area("Customer message", key="an_text", height=130,
                    max_chars=config.MESSAGE_HARD_LIMIT,
                    placeholder="Paste or type a customer message…")
if st.button("Analyse", type="primary", key="an_go"):
    if not text.strip():
        st.error("Please enter a message to analyse.")
        st.session_state.pop("an_result", None)
    else:
        st.session_state["an_result"] = text
        st.session_state["tried_analysis"] = True
        st.rerun()

analysed = st.session_state.get("an_result")
if analysed is None:
    st.caption("Results appear here after you click **Analyse**. Messages typed here are not "
               "saved — use *Submit Ticket* to save a ticket.")
    st.stop()

if analysed != text:
    st.warning("The message has changed since it was analysed. Click **Analyse** to update "
               "the results.")

# ----------------------------------------------------------------- run everything once
try:
    category = predict(analysed)
    category_error = None
except ModelUnavailableError as exc:
    category, category_error = None, str(exc)
try:
    tone_result = vader.analyse(analysed)
    tone_error = None
except vader.SentimentUnavailableError as exc:
    tone_result, tone_error = None, str(exc)
tone_score = tone_result.compound if tone_result else None
prio = score_priority(analysed, tone_score)

# --------------------------------------------------------------------- at a glance
st.subheader("At a glance")
with st.container(border=True):
    a1, a2, a3 = st.columns(3)
    a1.metric("Priority", prio.level or "—", help="Rule-based points system — see the "
              "Priority tab for every reason.")
    if category and category.label:
        a2.metric("Category", category.label,
                  delta=f"{category.confidence:.0%} confident", delta_color="off",
                  help="Predicted by the machine-learning model.")
    else:
        a2.metric("Category", "—", help=category_error or "No words to classify.")
    a3.metric("Tone of wording", (tone_result.label if tone_result and tone_result.label else "—"),
              help="Rule-based (VADER). A weak hint about mood — never used to decide urgency.")
    if prio.level:
        st.markdown("**Suggested next step:** " + ui.escape_md(ui.PRIORITY_TEXT[prio.level][1]))
    if category and category.is_uncertain:
        st.caption("The category is uncertain (below 50% confidence) — check it yourself.")

# --------------------------------------------------------------------------- details
t_prio, t_cat, t_tone, t_reply, t_text = st.tabs(
    ["Priority", "Category", "Tone of wording", "Suggested reply", "How the text was read"])
with t_prio:
    ui.priority_view(prio)
with t_cat:
    if category_error:
        st.error(f"Category prediction is unavailable: {category_error}")
    else:
        ui.category_view(category, load_metrics())
with t_tone:
    if tone_error:
        ui.sentiment_view(None, unavailable_message=tone_error)
    else:
        ui.sentiment_view(tone_result)
with t_reply:
    ui.suggested_reply_section(analysed, category.label if category else None, prio.level,
                               tone_result.label if tone_result else None, key_prefix="an")
with t_text:
    ui.preprocessing_view(preprocess(analysed), extract_info(analysed), key_prefix="an")
