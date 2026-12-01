"""SupportIQ entry point.  Run with:  streamlit run app.py"""
import streamlit as st

from supportiq.ui import state, theme

st.set_page_config(page_title="SupportIQ", page_icon="💬", layout="wide")
theme.apply()

pages = [
    st.Page("app_pages/home.py", title="Home", icon=":material/home:", default=True),
    st.Page("app_pages/submit_ticket.py", title="Submit Ticket", icon=":material/add_comment:"),
    st.Page("app_pages/analyse_ticket.py", title="Analyse Ticket", icon=":material/psychology:"),
    st.Page("app_pages/ticket_management.py", title="Ticket Management",
            icon=":material/inbox:"),
    st.Page("app_pages/dashboard.py", title="Analytics Dashboard", icon=":material/insights:"),
    st.Page("app_pages/reports.py", title="Reports", icon=":material/download:"),
    st.Page("app_pages/about.py", title="About SupportIQ", icon=":material/info:"),
]

navigation = st.navigation(pages)
state.sidebar()
navigation.run()
