from supportiq.ui import components as ui

ui.page_header("Analytics Dashboard",
               "Ticket volumes, common problems, sentiment and priority trends.")
ui.coming_soon("Phase 9", [
    "Totals for all, open, resolved and high-priority tickets.",
    "Average resolution time — only when the data has real resolved dates.",
    "Charts of categories, sentiment, priority and volume over time, each with a "
    "plain-English summary.",
    "Filters by date, category, priority, status and channel.",
])
