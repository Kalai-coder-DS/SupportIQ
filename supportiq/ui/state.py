"""Shared app state: the database repository and the workspace being viewed."""
from __future__ import annotations

import streamlit as st

from supportiq import config
from supportiq.data import ingestion
from supportiq.db.repository import TicketRepository

WORKSPACE_LABELS = {"live": "My tickets", "demo": "Demo data (synthetic)"}


@st.cache_resource(show_spinner=False)
def _repo_for(db_path: str) -> TicketRepository:
    return TicketRepository(db_path).init()


def get_repo() -> TicketRepository:
    return _repo_for(str(config.DB_PATH))


def current_workspace() -> str:
    return st.session_state.get("workspace", "live")


def sidebar() -> None:
    repo = get_repo()
    with st.sidebar:
        st.markdown("### Data")
        counts = {ws: repo.count_tickets(ws) for ws in WORKSPACE_LABELS}
        options = list(WORKSPACE_LABELS)
        st.radio(
            "Show tickets from",
            options,
            format_func=lambda ws: f"{WORKSPACE_LABELS[ws]} · {counts[ws]:,}",
            key="workspace",
            help="'My tickets' holds tickets you submit or upload. 'Demo data' holds "
                 "3,000 made-up tickets for trying the app. The two are never mixed.",
        )
        if current_workspace() == "demo":
            if counts["demo"] == 0:
                if st.button("Load demo data",
                             help="Adds 3,000 synthetic tickets to the demo workspace."):
                    with st.spinner("Loading demo data…"):
                        result = ingestion.load_demo_data(repo)
                    (st.success if result.ok else st.error)(result.message)
                    st.rerun()
            else:
                st.caption("Demo tickets are synthetic and do not represent real customers.")
                if st.button("Remove demo data"):
                    st.session_state["confirm_remove_demo"] = True
                if st.session_state.get("confirm_remove_demo"):
                    st.warning("Remove all demo tickets? You can load them again later.")
                    c1, c2 = st.columns(2)
                    if c1.button("Yes, remove", type="primary"):
                        repo.delete_workspace("demo")
                        st.session_state["confirm_remove_demo"] = False
                        st.rerun()
                    if c2.button("Cancel"):
                        st.session_state["confirm_remove_demo"] = False
                        st.rerun()
        st.divider()
        st.caption("New tickets and uploads are always saved to **My tickets**.")
