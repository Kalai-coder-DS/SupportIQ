import streamlit as st

from supportiq.analytics import metrics as M
from supportiq.ui import components as ui
from supportiq.ui.state import WORKSPACE_LABELS, current_workspace, get_enriched, get_repo

ws = current_workspace()
ui.page_header("Analytics Dashboard",
               f"Ticket volumes, common problems, priority and trends in {WORKSPACE_LABELS[ws]}.")
if ws == "demo":
    st.markdown(ui.badge("synthetic") + " Patterns here come from the data generator, not real "
                "customers.", unsafe_allow_html=True)

if get_repo().count_tickets(ws) == 0:
    ui.empty_state("Nothing to show yet",
                   "Add tickets on Submit Ticket, or choose Demo data in the sidebar and click "
                   "Load demo data to explore the dashboard.")
    st.stop()

try:
    from supportiq.analytics import charts
    import plotly  # noqa: F401
    charts_ok = True
except ImportError:
    charts_ok = False
    st.warning("Charts need the 'plotly' package (`pip install -r requirements.txt`). Figures "
               "are shown as tables instead.")

with st.spinner("Analysing tickets…"):
    result = get_enriched(ws)
for note in result.notes:
    st.caption(f"ⓘ {note}")

df, filters_text, undated = ui.ticket_filters(result.df, "dash")
st.markdown(f"Showing **{len(df):,}** of {len(result.df):,} tickets · filters: "
            f"{ui.escape_md(filters_text)}")
if undated:
    st.caption(f"{undated:,} ticket(s) without a date are hidden while a date range is set.")
if df.empty:
    ui.empty_state("No tickets match these filters", "Remove a filter to see results.")
    st.stop()


def show(fig_fn, data, table, key):
    """Chart when Plotly is available, plus a table view for accessibility."""
    if charts_ok:
        st.plotly_chart(fig_fn(data), key=key, config={"displayModeBar": False})
    else:
        st.dataframe(table, hide_index=True)
    with st.expander("Show data table"):
        st.dataframe(table, hide_index=True)


def share_table(t, label):
    return t.assign(share=t["share"].map("{:.1%}".format)).rename(
        columns={"label": label, "tickets": "Tickets", "share": "Share"})


# ------------------------------------------------------------------------- KPIs
k = M.kpis(df)
st.markdown(ui.badge("stat") + " Counted from the tickets", unsafe_allow_html=True)
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Total tickets", f"{k.total:,}")
m2.metric("Open", f"{k.open:,}", help="Open, In Progress or Pending Customer.")
m3.metric("Resolved", f"{k.resolved:,}", help="Resolved or Closed.")
m4.metric("High or Critical", f"{k.high_or_critical:,}",
          help="Rule-based priority. Critical: " + f"{k.critical:,}.")
m5.metric("Median resolution time",
          M.format_hours(k.resolution.median_hours) if k.resolution else "Not available",
          help=k.resolution_note)
caption = k.resolution_note
if k.status_not_provided:
    caption += f" {k.status_not_provided:,} ticket(s) have no status, so they are neither open nor resolved."
st.caption(caption)

# ------------------------------------------------------------------ categories
st.subheader("Which problems come up most?")
cat = M.category_counts(df)
st.markdown(ui.badge("ml") + " Counts of model predictions", unsafe_allow_html=True)
show(lambda d: charts.category_bar(d), cat, share_table(cat, "Predicted category"), "cat")
st.markdown(M.summary_category(cat, len(df)))

# -------------------------------------------------------------------- priority
left, right = st.columns(2)
with left:
    st.subheader("How urgent are the tickets?")
    pr = M.priority_counts(df)
    st.markdown(ui.badge("rule") + " Counts of rule-based priority", unsafe_allow_html=True)
    show(lambda d: charts.priority_bar(d), pr, share_table(pr, "Priority"), "prio")
    st.markdown(M.summary_priority(pr, len(df)))
with right:
    st.subheader("What tone do messages use?")
    tn = M.tone_counts(df)
    st.markdown(ui.badge("rule") + " Counts of tone of wording", unsafe_allow_html=True)
    show(lambda d: charts.tone_bar(d), tn, share_table(tn, "Tone"), "tone")
    st.markdown(M.summary_tone(tn, len(df)))
    if ws == "demo":
        st.caption("On the demo data, many messages start with polite phrases such as \"Hi, "
                   "hope you're doing well\", which VADER reads as positive even when the "
                   "message reports a problem.")

# ---------------------------------------------------------------- over time
st.subheader("How is ticket volume changing?")
vol, unit, missing = M.volume_over_time(df)
if vol.empty:
    st.info("No ticket dates are available, so volume over time can't be shown.")
else:
    show(lambda d: charts.volume_line(d, unit), vol,
         vol.assign(period=vol["period"].dt.strftime("%d %b %Y"),
                    is_partial=vol["is_partial"].map({True: "Incomplete", False: ""})).rename(
             columns={"period": f"{unit.title()} starting", "tickets": "Tickets",
                      "is_partial": "Note"}), "vol")
    st.markdown(M.summary_volume(vol, unit))
    if missing:
        st.caption(f"{missing:,} ticket(s) without a date are not included in this chart.")

# --------------------------------------------------------- category x priority
st.subheader("Which problems are most urgent?")
tab = M.category_priority(df)
if tab.empty:
    st.info("Needs both category predictions and priorities.")
else:
    show(lambda d: charts.category_priority_stacked(d), tab,
         tab.reset_index().rename(columns={"predicted_category": "Predicted category"}), "catprio")
    share_hc = (tab[["High", "Critical"]].sum(axis=1) / tab.sum(axis=1)).sort_values(ascending=False)
    top = share_hc.index[0]
    st.markdown(f"**{top}** has the largest share of High or Critical tickets "
                f"({share_hc.iloc[0]:.0%} of its tickets).")

# -------------------------------------------------------------------- phrases
st.subheader("What do customers say most often?")
ph = M.top_phrases(df)
st.markdown(ui.badge("stat") + " Two- and three-word phrases, counted per ticket after "
            "cleaning (greetings and sign-offs left out)", unsafe_allow_html=True)
if ph.empty:
    st.info("Not enough tickets share the same phrases to show this.")
else:
    show(lambda d: charts.phrases_bar(d), ph, share_table(ph.rename(columns={"phrase": "label"}),
                                                          "Phrase"), "phr")
    st.caption("Phrases point to common situations. On the demo data many of them come from "
               "sentences the generator repeats.")

# ---------------------------------------------------------------- departments
dept = M.department_table(df)
if dept is not None:
    st.subheader("How are the teams doing?")
    st.markdown(ui.badge("stat") + " Per department", unsafe_allow_html=True)
    st.dataframe(
        dept.rename(columns={
            "department": "Department", "tickets": "Tickets",
            "high_or_critical_share": "High/Critical", "open": "Open",
            "median_resolution_hours": "Median resolution (hours)",
            "resolved_with_dates": "Resolved (with dates)"}),
        hide_index=True,
        column_config={
            "High/Critical": st.column_config.NumberColumn(format="percent"),
            "Median resolution (hours)": st.column_config.NumberColumn(format="%.1f")})
    st.caption("Click a column heading to sort. Every resolution time is in hours so rows can "
               "be compared directly.")
    st.caption("Department is copied from the data (who the ticket was routed to). Resolution "
               "time uses only resolved tickets with both dates.")
