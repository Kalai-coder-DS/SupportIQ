"""Headless UI tests using Streamlit's AppTest.

These run only where Streamlit is installed (they are skipped otherwise).
Each test uses its own temporary database, so your real data is never touched.
"""
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from supportiq import config  # noqa: E402

TIMEOUT = 60
# AppTest resolves relative paths from this test file's folder, so use absolute paths.
ROOT = config.PROJECT_ROOT


def app_file(relative: str) -> str:
    return str(ROOT / relative)

PAGES = ["home", "submit_ticket", "analyse_ticket", "ticket_management", "dashboard",
         "reports", "about"]


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    import streamlit as st
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "ui_test.db")
    # Never call a real AI service from tests, even if a .env file is present.
    monkeypatch.delenv("SUPPORTIQ_LLM_PROVIDER", raising=False)
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


def no_exceptions(at):
    assert not at.exception, [e.value for e in at.exception]


def test_app_shell_loads():
    at = AppTest.from_file(app_file("app.py"), default_timeout=TIMEOUT).run()
    no_exceptions(at)
    assert any("Welcome to SupportIQ" in t.value for t in at.title)


@pytest.mark.parametrize("page", [p for p in PAGES if p != "home"])
def test_each_page_loads_with_empty_database(page):
    at = AppTest.from_file(app_file(f"app_pages/{page}.py"), default_timeout=TIMEOUT).run()
    no_exceptions(at)


@pytest.mark.parametrize("page", [p for p in PAGES if p != "home"])
def test_each_page_loads_in_demo_workspace(page):
    from supportiq.data import ingestion
    from supportiq.ui.state import get_repo
    ingestion.load_demo_data(get_repo())
    at = AppTest.from_file(app_file(f"app_pages/{page}.py"), default_timeout=TIMEOUT)
    at.session_state["workspace"] = "demo"
    at.run()
    no_exceptions(at)


def test_submit_empty_ticket_shows_error_and_saves_nothing():
    at = AppTest.from_file(app_file("app_pages/submit_ticket.py"), default_timeout=TIMEOUT).run()
    at.button[0].click().run()  # first button on the page is "Save ticket"
    no_exceptions(at)
    assert any("empty" in e.value.lower() for e in at.error)
    from supportiq.ui.state import get_repo
    assert get_repo().count_tickets("live") == 0


def test_submit_valid_ticket_is_saved_and_form_cleared():
    at = AppTest.from_file(app_file("app_pages/submit_ticket.py"), default_timeout=TIMEOUT).run()
    at.text_area(key="f_message").input("I paid three days ago and nothing has arrived.")
    at.text_input(key="f_customer").input("CUST-1")
    at.button[0].click().run()
    no_exceptions(at)
    from supportiq.ui.state import get_repo
    assert get_repo().count_tickets("live") == 1
    assert any("was saved" in s.value for s in at.success)
    assert at.text_area(key="f_message").value == ""


def test_management_lists_demo_tickets():
    from supportiq.data import ingestion
    from supportiq.ui.state import get_repo
    ingestion.load_demo_data(get_repo())
    at = AppTest.from_file(app_file("app_pages/ticket_management.py"), default_timeout=TIMEOUT)
    at.session_state["workspace"] = "demo"
    at.run()
    no_exceptions(at)
    assert any("3,000" in m.value for m in at.markdown)
    at.text_input(key="tm_search").input("zzzz-no-such-ticket").run()
    # the "no results" message is now an empty-state card (rendered as markdown)
    assert any("No tickets match" in m.value for m in at.markdown)


def test_analyse_page_shows_category_prediction():
    at = AppTest.from_file(app_file("app_pages/analyse_ticket.py"), default_timeout=TIMEOUT).run()
    at.button(key="sample_Double charge").click().run()
    at.button(key="an_go").click().run()
    no_exceptions(at)
    labels = {m.label: m.value for m in at.metric}
    assert labels.get("Predicted category") == "Payment and Billing"
    assert labels.get("Model confidence", "").endswith("%")


def test_about_page_shows_measured_metrics():
    at = AppTest.from_file(app_file("app_pages/about.py"), default_timeout=TIMEOUT).run()
    no_exceptions(at)
    assert any(m.label.startswith("Test accuracy") for m in at.metric)


def test_analyse_page_shows_sentiment():
    pytest.importorskip("vaderSentiment")
    at = AppTest.from_file(app_file("app_pages/analyse_ticket.py"), default_timeout=TIMEOUT).run()
    at.text_area(key="an_text").input("Thank you so much, the team was really helpful!")
    at.button(key="an_go").click().run()
    no_exceptions(at)
    labels = {m.label: m.value for m in at.metric}
    assert labels.get("Tone of wording") == "Positive"


def test_analyse_page_shows_priority_with_reasons():
    at = AppTest.from_file(app_file("app_pages/analyse_ticket.py"), default_timeout=TIMEOUT).run()
    at.button(key="sample_Delayed paid order").click().run()
    at.button(key="an_go").click().run()
    no_exceptions(at)
    labels = {m.label: m.value for m in at.metric}
    assert labels.get("Priority") in {"High", "Critical"}
    assert any("Money taken" in m.value for m in at.markdown)


def test_reply_template_when_ai_is_off():
    at = AppTest.from_file(app_file("app_pages/analyse_ticket.py"), default_timeout=TIMEOUT).run()
    at.button(key="sample_Double charge").click().run()
    at.button(key="an_go").click().run()
    at.button(key="an_draft").click().run()
    no_exceptions(at)
    draft = at.text_area(key="an_reply_text").value
    assert draft.startswith("Hello [Customer name],") and "[Agent name]" in draft


def test_dashboard_with_demo_data():
    from supportiq.data import ingestion
    from supportiq.ui.state import get_repo
    ingestion.load_demo_data(get_repo())
    at = AppTest.from_file(app_file("app_pages/dashboard.py"), default_timeout=TIMEOUT)
    at.session_state["workspace"] = "demo"
    at.run()
    no_exceptions(at)
    labels = {m.label: m.value for m in at.metric}
    assert labels.get("Total tickets") == "3,000"


def test_reports_export_passes_consistency_check():
    from supportiq.data import ingestion
    from supportiq.ui.state import get_repo
    ingestion.load_demo_data(get_repo())
    at = AppTest.from_file(app_file("app_pages/reports.py"), default_timeout=TIMEOUT)
    at.session_state["workspace"] = "demo"
    at.run()
    no_exceptions(at)
    assert any(s.value.startswith("Checked:") for s in at.success)


def test_analyse_page_shows_at_a_glance_summary():
    at = AppTest.from_file(app_file("app_pages/analyse_ticket.py"), default_timeout=TIMEOUT).run()
    at.button(key="sample_Double charge").click().run()
    at.button(key="an_go").click().run()
    no_exceptions(at)
    labels = [m.label for m in at.metric]
    assert {"Priority", "Category", "Tone of wording"} <= set(labels)
    assert len(at.tabs) >= 5


def test_about_page_has_overview_and_technical_tabs():
    at = AppTest.from_file(app_file("app_pages/about.py"), default_timeout=TIMEOUT).run()
    no_exceptions(at)
    assert [t.label for t in at.tabs][:5] == ["Overview", "Category model", "Tone of wording",
                                              "Priority rules", "AI replies"]
