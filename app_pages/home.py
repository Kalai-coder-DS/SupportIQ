import streamlit as st

from supportiq.ui import components as ui
from supportiq.ui.state import current_workspace, get_repo

ui.page_header("Welcome to SupportIQ",
               "Understand, sort and prioritise customer support tickets — with every result "
               "explained in plain English.")

st.subheader("How it works")
ui.flow(["Customer message", "Text processing", "AI/NLP analysis", "Priority assessment",
         "Recommended action", "Analytics"])
st.caption("The analysis steps are being built phase by phase. Today you can add, import, "
           "browse and manage tickets.")

c1, c2, c3 = st.columns(3)
with c1:
    ui.card("What it does",
            "Reads each customer message and suggests what it's about, how the customer feels "
            "and how urgent it is — then shows trends across all tickets.")
with c2:
    ui.card("Why it matters",
            "Support teams get hundreds of messages. Seeing the urgent ones first and spotting "
            "common complaints saves time and keeps customers happy.")
with c3:
    ui.card("What you can do",
            "Submit or upload tickets, review them, update their status, add notes, and "
            "(soon) see predictions, priorities, suggested replies and a dashboard.")

st.subheader("Get started")
repo = get_repo()
live, demo = repo.count_tickets("live"), repo.count_tickets("demo")

g1, g2 = st.columns(2)
with g1:
    st.markdown("**Use your own tickets**")
    st.markdown(f"You have **{live:,}** ticket(s) saved.")
    st.page_link("app_pages/submit_ticket.py", label="Submit a ticket or upload a CSV",
                 icon=":material/add_comment:")
with g2:
    st.markdown("**Try the demo data**")
    st.markdown(f"Demo workspace: **{demo:,}** synthetic ticket(s). "
                + ("Switch to *Demo data* in the sidebar to explore them." if demo
                   else "Choose *Demo data* in the sidebar, then click *Load demo data*."))
    st.markdown(ui.badge("synthetic"), unsafe_allow_html=True)

if live or demo:
    st.page_link("app_pages/ticket_management.py", label="Browse and manage tickets",
                 icon=":material/inbox:")

with st.expander("Plain-English glossary"):
    st.markdown(
        "- **Ticket** — one message a customer sent to support.\n"
        "- **Category** — the kind of problem (billing, delivery, login…).\n"
        "- **Sentiment** — whether the message sounds positive, neutral or negative.\n"
        "- **Priority** — how quickly the ticket should be looked at.\n"
        "- **ML model** — a program that learned patterns from labelled example tickets.\n"
        "- **Rule-based** — fixed, readable rules (e.g. 'mentions *charged twice*').\n"
        "- **Synthetic data** — realistic but made-up data used for demonstration.")

st.caption(f"Currently viewing: **{'Demo data' if current_workspace() == 'demo' else 'My tickets'}**")
