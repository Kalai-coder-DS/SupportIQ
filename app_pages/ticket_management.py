import datetime as dt

import streamlit as st

from supportiq.data import schema
from supportiq.db.repository import TicketNotFoundError
from supportiq.models.classifier import ModelUnavailableError, predict
from supportiq.nlp.preprocessing import extract_info, preprocess
from supportiq.priority.rules import score_frame, score_priority
from supportiq.sentiment import vader
from supportiq.ui import components as ui
from supportiq.ui.state import WORKSPACE_LABELS, current_workspace, get_repo

repo = get_repo()
ws = current_workspace()

ui.page_header("Ticket Management",
               f"Search, review and update tickets in {WORKSPACE_LABELS[ws]}.")
if ws == "demo":
    st.markdown(ui.badge("synthetic"), unsafe_allow_html=True)

total = repo.count_tickets(ws)
if total == 0:
    if ws == "demo":
        ui.empty_state("The demo workspace is empty",
                       "Click Load demo data in the sidebar to add 3,000 synthetic tickets.")
    else:
        ui.empty_state("No tickets yet",
                       "Go to Submit Ticket to type one in or upload a CSV — or choose Demo "
                       "data in the sidebar to explore with made-up tickets.")
    st.stop()

ui.flash()

# ----------------------------------------------------------------------------- filters
with st.container(border=True):
    f1, f2, f3 = st.columns([2, 1, 1])
    search = f1.text_input("Search", placeholder="Ticket ID, customer, subject or message text",
                           key="tm_search")
    status_options = schema.STATUSES + ["Not provided"]
    statuses = f2.multiselect("Status", status_options, key="tm_status")
    channels = f3.multiselect("Channel", repo.distinct_values(ws, "channel"), key="tm_channel")
    use_dates = st.checkbox("Filter by ticket date", key="tm_use_dates")
    date_from = date_to = None
    if use_dates:
        d1, d2 = st.columns(2)
        date_from = d1.date_input("From", value=dt.date.today() - dt.timedelta(days=30),
                                  key="tm_from")
        date_to = d2.date_input("To", value=dt.date.today(), key="tm_to")
        if date_from > date_to:
            st.warning("'From' is after 'To', so no tickets can match.")
        st.caption("Tickets without a date are hidden while this filter is on.")

filters = dict(search=search, statuses=statuses or None, channels=channels or None,
               date_from=date_from, date_to=date_to)
LIMIT = 500
results = repo.list_tickets(ws, limit=LIMIT, **filters)
matched = repo.count_matching(ws, **filters) if len(results) == LIMIT else len(results)

st.markdown(f"**{matched:,}** of {total:,} tickets match"
            + (f" — showing the newest {LIMIT}." if matched > LIMIT else "."))

if results.empty:
    ui.empty_state("No tickets match", "Try clearing the search or removing a filter.")
    st.stop()

display = results[["ticket_id", "created_at", "status", "channel", "customer_id",
                   "subject", "message"]].copy()
try:
    _tones = vader.analyse_frame(results)["sentiment_score"].tolist()
except vader.SentimentUnavailableError:
    _tones = None
display.insert(1, "priority", score_frame(results, tone_scores=_tones)["priority"].values)
display["status"] = display["status"].fillna("Not provided")
display["message"] = display["message"].str.slice(0, 120)
st.dataframe(display, hide_index=True, height=320,
             column_config={"ticket_id": "Ticket", "priority": "Priority (rules)",
                            "created_at": "Created",
                            "status": "Status", "channel": "Channel",
                            "customer_id": "Customer", "subject": "Subject",
                            "message": "Message (first 120 characters)"})

# ------------------------------------------------------------------------ ticket detail
st.subheader("Ticket details")
ids = results["ticket_id"].tolist()
selected = st.selectbox("Open a ticket", ids, key="tm_selected",
                        help="Only tickets in the list above can be opened.")
ticket = repo.get_ticket(ws, selected)
if ticket is None:
    st.error("That ticket no longer exists. It may have been removed.")
    st.stop()

left, right = st.columns([3, 2])
with left:
    st.markdown("#### " + ui.escape_md(ticket["ticket_id"])
                + (" — " + ui.escape_md(ticket["subject"]) if ticket["subject"] else ""))
    ui.show_message("Customer message (original, unchanged)", ticket["message"],
                    key=f"msg_{ticket['ticket_id']}")
    msg = ticket["message"]
    try:
        pred, pred_error = predict(msg), None
    except ModelUnavailableError as exc:
        pred, pred_error = None, str(exc)
    try:
        tone_result, tone_error = vader.analyse(msg), None
    except vader.SentimentUnavailableError as exc:
        tone_result, tone_error = None, str(exc)
    prio = score_priority(msg, tone_result.compound if tone_result else None)

    g1, g2, g3 = st.columns(3)
    g1.metric("Priority", prio.level or "—")
    g2.metric("Category", pred.label if pred and pred.label else "—")
    g3.metric("Tone of wording", tone_result.label if tone_result and tone_result.label else "—")

    t_details, t_analysis, t_reply, t_text = st.tabs(
        ["Details", "Analysis", "Suggested reply", "How the text was read"])
    with t_details:
        info = {
            "Customer": ticket["customer_id"] or "Not provided",
            "Channel": ticket["channel"] or "Not provided",
            "Department": ticket["department"] or "Not provided",
            "Created": ticket["created_at"] or "Not provided",
            "Resolved": ticket["resolved_at"] or "—",
            "Known category (from the data)": ticket["category_label"] or "Not provided",
            "Added via": {"form": "Submit form", "upload": "CSV upload",
                          "sample": "Synthetic demo data"}[ticket["source"]],
        }
        st.table({"Field": list(info), "Value": list(info.values())})
    with t_analysis:
        ui.priority_view(prio)
        st.divider()
        if pred_error:
            st.error(f"Category prediction is unavailable: {pred_error}")
        else:
            ui.category_view(pred)
            known = ticket["category_label"]
            if known and pred.label:
                if known == pred.label:
                    st.success(f"Matches the known category from the data ({known}).")
                else:
                    st.info(f"The known category in the data is **{ui.escape_md(known)}**, so "
                            "the model got this one wrong.")
        st.divider()
        if tone_error:
            ui.sentiment_view(None, unavailable_message=tone_error)
        else:
            ui.sentiment_view(tone_result)
    with t_reply:
        def _save_draft(text, _tid=ticket["ticket_id"]):
            try:
                repo.add_note(ws, _tid, "Draft reply (not sent):\n" + text,
                              author="SupportIQ draft")
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.session_state["flash"] = "Draft saved as an internal note."
                st.rerun()

        ui.suggested_reply_section(msg, pred.label if pred else None, prio.level,
                                   tone_result.label if tone_result else None,
                                   key_prefix=f"tm_{ticket['ticket_id']}",
                                   on_save_note=_save_draft)
    with t_text:
        ui.preprocessing_view(preprocess(msg), extract_info(msg),
                              key_prefix=f"tm_{ticket['ticket_id']}")

with right:
    with st.container(border=True):
        st.markdown("**Status**")
        current = ticket["status"]
        st.markdown(f"Current: **{current or 'Not provided'}**")
        with st.form(f"status_form_{ticket['ticket_id']}"):
            new_status = st.selectbox(
                "Change to", schema.STATUSES,
                index=schema.STATUSES.index(current) if current in schema.STATUSES else 0)
            reason = st.text_input("Reason (optional)")
            if st.form_submit_button("Update status"):
                try:
                    changed = repo.update_status(ws, ticket["ticket_id"], new_status, reason)
                except (ValueError, TicketNotFoundError) as exc:
                    st.error(str(exc))
                else:
                    if changed:
                        st.session_state["flash"] = f"Status changed to {new_status}."
                        st.rerun()
                    else:
                        st.info("The status is already set to that value.")
        history = repo.get_status_history(ws, ticket["ticket_id"])
        if not history.empty:
            st.caption("History")
            st.dataframe(history, hide_index=True,
                         column_config={"old_status": "From", "new_status": "To",
                                        "note": "Reason", "changed_at": "When"})

    with st.container(border=True):
        st.markdown("**Internal notes**")
        st.caption("Visible to your team only. Never sent to the customer.")
        with st.form(f"note_form_{ticket['ticket_id']}", clear_on_submit=True):
            body = st.text_area("Add a note", height=90, max_chars=2000)
            author = st.text_input("Your name (optional)")
            if st.form_submit_button("Save note"):
                try:
                    repo.add_note(ws, ticket["ticket_id"], body, author)
                except (ValueError, TicketNotFoundError) as exc:
                    st.error(str(exc))
                else:
                    st.session_state["flash"] = "Note saved."
                    st.rerun()
        notes = repo.get_notes(ws, ticket["ticket_id"])
        if notes.empty:
            st.caption("No notes yet.")
        for _, n in notes.iterrows():
            st.markdown(f"**{ui.escape_md(n['author'] or 'Anonymous')}** · {n['created_at']}")
            st.text(n["body"])
