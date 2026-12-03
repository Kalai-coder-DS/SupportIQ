import streamlit as st

from supportiq.ui import components as ui
from supportiq.ui.state import get_repo

SAMPLE = ("I paid for my order three days ago, but I still haven't received it. I have "
          "contacted support twice, but nobody has responded.")


def _try_sample() -> None:
    st.session_state["an_text"] = SAMPLE
    st.session_state["an_result"] = SAMPLE
    st.session_state["tried_analysis"] = True


ui.page_header("Welcome to SupportIQ",
               "Understand, sort and prioritise customer support tickets — with every result "
               "explained in plain English.")

c1, c2 = st.columns([3, 2])
with c1:
    st.markdown("SupportIQ reads each customer message and tells you **what it is about**, "
                "**how urgent it looks** and **what to do next**. It also suggests a reply "
                "and shows trends across all your tickets.")
    if st.button("Analyse a sample ticket now", type="primary", on_click=_try_sample,
                 key="home_try"):
        st.switch_page("app_pages/analyse_ticket.py")
    st.caption("Takes a few seconds. Nothing is saved.")
with c2:
    with st.container(border=True):
        st.markdown("**Sample ticket**")
        st.markdown(f"*“{SAMPLE}”*")

# ---------------------------------------------------------------- getting started
repo = get_repo()
live, demo = repo.count_tickets("live"), repo.count_tickets("demo")
tasks = [("Analyse a message", bool(st.session_state.get("tried_analysis")
                                    or st.session_state.get("an_result"))),
         ("Load the demo data", demo > 0),
         ("Add one of your own tickets", live > 0)]
done = sum(ok for _, ok in tasks)
st.subheader("Getting started" + (" — all done!" if done == len(tasks) else f" ({done} of {len(tasks)} done)"))
for label, ok in tasks:
    st.markdown(("✅ " if ok else "⬜ ") + label)
g1, g2, g3 = st.columns(3)
ui.page_link("app_pages/analyse_ticket.py", "Analyse Ticket", ":material/psychology:", g1)
g2.markdown("Demo data: choose **Demo data** in the sidebar, then **Load demo data**.")
ui.page_link("app_pages/submit_ticket.py", "Submit Ticket", ":material/add_comment:", g3)

# ---------------------------------------------------------------- how it works
st.subheader("How it works")
ui.flow(["Customer message", "Text processing", "AI/NLP analysis", "Priority assessment",
         "Recommended action", "Analytics"])
w1, w2, w3 = st.columns(3)
with w1:
    ui.card("1 · Read the message",
            "The text is tidied up (links, amounts and personal data are masked) so the "
            "important words stand out.")
with w2:
    ui.card("2 · Analyse it",
            "A trained model suggests the category. Fixed rules judge the priority and the "
            "tone of wording — and show the words behind every result.")
with w3:
    ui.card("3 · Act on it",
            "You get a suggested next step and a reply draft to edit. The dashboard shows "
            "what customers contact you about most.")

st.subheader("What the labels mean")
st.caption("Every result carries one of these labels, so you always know where it came from.")
ui.badge_legend()

with st.expander("Plain-English glossary"):
    st.markdown(
        "- **Ticket** — one message a customer sent to support.\n"
        "- **Category** — the kind of problem (billing, delivery, login…).\n"
        "- **Tone of wording** — whether the message *sounds* positive, neutral or negative.\n"
        "- **Priority** — how quickly the ticket should be looked at.\n"
        "- **Confidence** — how sure the model is about its prediction (0–100%).\n"
        "- **ML model** — a program that learned patterns from labelled example tickets.\n"
        "- **Rule-based** — fixed, readable rules (e.g. 'mentions *charged twice*').\n"
        "- **Synthetic data** — realistic but made-up data used for demonstration.")
