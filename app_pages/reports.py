import pandas as pd
import streamlit as st

from supportiq.analytics import report as R
from supportiq.models import classifier
from supportiq.ui import components as ui
from supportiq.ui.state import WORKSPACE_LABELS, current_workspace, get_enriched, get_repo

ws = current_workspace()
ui.page_header("Reports", f"Download analysed tickets and a summary report for "
                          f"{WORKSPACE_LABELS[ws]}.")
if get_repo().count_tickets(ws) == 0:
    ui.empty_state("Nothing to report yet",
                   "Add tickets on Submit Ticket, or load the demo data from the sidebar.")
    st.stop()

with st.spinner("Analysing tickets…"):
    result = get_enriched(ws)
df, filters_text, undated = ui.ticket_filters(result.df, "rep")
st.markdown(f"**{len(df):,}** ticket(s) selected · filters: {ui.escape_md(filters_text)}")
if undated:
    st.caption(f"{undated:,} ticket(s) without a date are excluded by the date range.")
if df.empty:
    ui.empty_state("No tickets match these filters", "Remove a filter to see results.")
    st.stop()

stamp = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
file_stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M")
prefix = f"supportiq_{'demo' if ws == 'demo' else 'tickets'}_{file_stamp}"

# --------------------------------------------------------------------- CSV export
st.subheader("1. Analysed tickets (CSV)")
st.markdown("One row per ticket with the original fields and the analysis results: "
            f"{ui.badge('ml')} category, {ui.badge('rule')} tone and priority (with the rules "
            "that added points).", unsafe_allow_html=True)
export = R.build_export(df)
try:
    model = classifier.load_model()
except classifier.ModelUnavailableError:
    model = None
problems = R.validate_export(export, df, model)
if problems:
    st.error("The export failed its consistency check, so it can't be downloaded:")
    for p in problems:
        st.markdown(f"- {ui.escape_md(p)}")
else:
    st.success(f"Checked: {len(export):,} rows, one per selected ticket ID; messages match their "
               "IDs; category and priority recomputed for a random sample of rows match.")
    st.download_button("Download analysed tickets (CSV)",
                       export.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"{prefix}.csv", mime="text/csv")
with st.expander("What each analysis column means"):
    st.dataframe([{"Column": c, "Meaning": m} for c, m in R.COLUMN_NOTES.items()],
                 hide_index=True)

# ------------------------------------------------------------------ summary report
st.subheader("2. Summary report")
md = R.summary_markdown(df, f"SupportIQ summary — {WORKSPACE_LABELS[ws]}", filters_text,
                        result.notes, stamp, synthetic=(ws == "demo"))
c1, c2 = st.columns(2)
c1.download_button("Download report (HTML — opens in any browser)",
                   R.markdown_to_html(md, "SupportIQ summary").encode("utf-8"),
                   file_name=f"{prefix}_summary.html", mime="text/html")
c2.download_button("Download report (Markdown)", md.encode("utf-8"),
                   file_name=f"{prefix}_summary.md", mime="text/markdown")
with st.expander("Preview the report"):
    st.markdown(md)

# ----------------------------------------------------------------------- charts
st.subheader("3. Charts")
try:
    from supportiq.analytics import charts
    from supportiq.analytics import metrics as M
    import plotly  # noqa: F401
except ImportError:
    st.info("Chart export needs the 'plotly' package (`pip install -r requirements.txt`).")
else:
    vol, unit, _ = M.volume_over_time(df)
    figs = [("Which problems come up most?", charts.category_bar(M.category_counts(df))),
            ("How urgent are the tickets?", charts.priority_bar(M.priority_counts(df))),
            ("What tone do messages use?", charts.tone_bar(M.tone_counts(df)))]
    if not vol.empty:
        figs.append(("How is ticket volume changing?", charts.volume_line(vol, unit)))
    parts = [f"<h2>{t}</h2>" + f.to_html(full_html=False,
                                          include_plotlyjs=(i == 0))
             for i, (t, f) in enumerate(figs)]
    page = ("<!DOCTYPE html><html><head><meta charset='utf-8'><title>SupportIQ charts</title>"
            "</head><body style='font-family:sans-serif;max-width:960px;margin:24px auto'>"
            f"<h1>SupportIQ charts</h1><p>Generated {stamp}. Filters: {filters_text}.</p>"
            + "".join(parts) + "</body></html>")
    st.download_button("Download charts (interactive HTML, works offline)",
                       page.encode("utf-8"), file_name=f"{prefix}_charts.html",
                       mime="text/html")
    st.caption("Open the file in a browser; hover over the charts to see exact values.")
