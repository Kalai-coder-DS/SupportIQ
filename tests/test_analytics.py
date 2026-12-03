import numpy as np
import pandas as pd
import pytest

from supportiq import config
from supportiq.analytics import enrich as E
from supportiq.analytics import metrics as M
from supportiq.analytics import report as R
from supportiq.models import classifier
from supportiq.priority.rules import LEVELS
from tests.test_sentiment import FakeAnalyzer

T = pd.Timestamp


def frame(rows):
    base = {"ticket_id": None, "message": "hello", "status": None, "created_at": pd.NaT,
            "resolved_at": pd.NaT, "channel": None, "department": None,
            "predicted_category": None, "priority": None, "tone": None}
    df = pd.DataFrame([{**base, **r} for r in rows])
    for c in ("created_at", "resolved_at"):
        df[c] = pd.to_datetime(df[c], format="mixed")
    return df


@pytest.fixture(scope="module")
def demo():
    df = pd.read_csv(config.SAMPLE_TICKETS_CSV, dtype=str, keep_default_na=False).replace("", None)
    return E.enrich(df, analyzer=FakeAnalyzer()).df


# ------------------------------------------------------------------------- KPIs
def test_kpis_counts():
    df = frame([{"ticket_id": "a", "status": "Open", "priority": "High"},
                {"ticket_id": "b", "status": "Pending Customer", "priority": "Critical"},
                {"ticket_id": "c", "status": "Closed", "priority": "Low"},
                {"ticket_id": "d", "status": None, "priority": "Medium"}])
    k = M.kpis(df)
    assert (k.total, k.open, k.resolved, k.status_not_provided) == (4, 2, 1, 1)
    assert (k.high_or_critical, k.critical) == (2, 1)


def test_resolution_uses_only_resolved_tickets_with_both_dates():
    df = frame([
        {"ticket_id": "a", "status": "Resolved", "created_at": "2026-11-01 10:00",
         "resolved_at": "2026-11-01 12:00"},                                      # 2 h
        {"ticket_id": "b", "status": "Closed", "created_at": "2026-11-01 10:00",
         "resolved_at": "2026-11-02 10:00"},                                      # 24 h
        {"ticket_id": "c", "status": "Resolved", "created_at": "2026-11-01"},     # no end date
        {"ticket_id": "d", "status": "Open", "created_at": "2026-11-01",
         "resolved_at": "2026-11-09"},                                            # not resolved
    ])
    res, note = M.resolution_stats(df)
    assert res.tickets_used == 2 and res.median_hours == pytest.approx(13.0)
    assert res.excluded_resolved_without_dates == 1 and "left out" in note


def test_resolution_not_invented_without_dates():
    df = frame([{"ticket_id": "a", "status": "Resolved"}])
    res, note = M.resolution_stats(df)
    assert res is None and "can't be calculated" in note
    assert M.kpis(frame([{"ticket_id": "a", "status": "Open"}])).resolution is None


@pytest.mark.parametrize("hours,text", [(0.5, "30 min"), (5, "5.0 h"), (72, "3.0 days")])
def test_format_hours(hours, text):
    assert M.format_hours(hours) == text


# ---------------------------------------------------------------------- filters
@pytest.fixture
def small():
    return frame([
        {"ticket_id": "a", "created_at": "2026-11-01", "predicted_category": "Other",
         "priority": "Low", "status": "Open", "channel": "Email"},
        {"ticket_id": "b", "created_at": "2026-11-15", "predicted_category": "Technical Issues",
         "priority": "High", "status": None, "channel": "Chat"},
        {"ticket_id": "c", "predicted_category": "Other", "priority": "Critical",
         "status": "Closed", "channel": "Email"},  # no date
    ])


def test_filters(small):
    ids = lambda d: list(d["ticket_id"])  # noqa: E731
    assert ids(M.filter_tickets(small)) == ["a", "b", "c"]
    assert ids(M.filter_tickets(small, "2026-11-10", "2026-11-30")) == ["b"]  # undated excluded
    assert ids(M.filter_tickets(small, date_to="2026-11-01")) == ["a"]        # end day inclusive
    assert ids(M.filter_tickets(small, categories=["Other"])) == ["a", "c"]
    assert ids(M.filter_tickets(small, priorities=["High", "Critical"])) == ["b", "c"]
    assert ids(M.filter_tickets(small, statuses=["Not provided"])) == ["b"]
    assert ids(M.filter_tickets(small, statuses=["Open", "Not provided"])) == ["a", "b"]
    assert ids(M.filter_tickets(small, channels=["Email"], priorities=["Low"])) == ["a"]
    assert M.filter_tickets(small, categories=["Account and Login"]).empty


# ---------------------------------------------------------------- distributions
def test_counts_order_missing_and_shares(small):
    pr = M.priority_counts(small)
    assert list(pr["label"]) == ["Low", "High", "Critical"]
    st = M.status_counts(small)
    assert "Not provided" in list(st["label"]) and st["share"].sum() == pytest.approx(1)


def test_category_counts_sorted_by_size_regression(demo):
    cat = M.category_counts(demo)
    assert list(cat["tickets"]) == sorted(cat["tickets"], reverse=True)
    top = demo["predicted_category"].value_counts().idxmax()
    assert cat.iloc[0]["label"] == top
    assert f"**{top}**" in M.summary_category(cat, len(demo))


def test_category_priority_table(demo):
    tab = M.category_priority(demo)
    assert list(tab.columns) == LEVELS
    assert tab.values.sum() == demo.dropna(subset=["predicted_category", "priority"]).shape[0]


# ------------------------------------------------------------------ over time
def test_volume_daily_and_missing(small):
    vol, unit, missing = M.volume_over_time(small)
    assert unit == "day" and missing == 1 and vol["tickets"].sum() == 2


def test_volume_weekly_for_long_ranges(demo):
    vol, unit, missing = M.volume_over_time(demo)
    assert unit == "week" and vol["tickets"].sum() == demo["created_at"].notna().sum()


def test_volume_without_dates():
    vol, unit, missing = M.volume_over_time(frame([{"ticket_id": "a"}]))
    assert vol.empty and missing == 1


# -------------------------------------------------------------------- phrases
def test_top_phrases_skip_courtesy_generic_and_duplicates():
    msgs = (["Hi team, hope you are doing well. The app keeps crashing on checkout."] * 5
            + ["Thanks in advance. My refund not received yet."] * 4
            + ["Order number 12345. Order id here."] * 4)
    df = pd.DataFrame({"message": msgs})
    phrases = list(M.top_phrases(df)["phrase"])
    assert not any(w in p.split() for p in phrases for w in ("hope", "thanks", "hi"))
    assert "order number" not in phrases and "order id" not in phrases
    # one phrase per repeated sentence, not every overlapping piece of it
    assert sum("crash" in p or "checkout" in p for p in phrases) == 1
    assert sum("refund" in p or "received" in p for p in phrases) == 1


def test_top_phrases_too_few_tickets():
    assert M.top_phrases(pd.DataFrame({"message": ["only one"]})).empty


# ---------------------------------------------------------------- departments
def test_department_table(small, demo):
    assert M.department_table(small) is None
    dept = M.department_table(demo)
    assert dept["tickets"].sum() == demo["department"].notna().sum()


# --------------------------------------------------------------------- enrich
def test_enrich_keeps_ticket_alignment():
    df = pd.DataFrame({"ticket_id": ["Z", "A", "M"],
                       "message": ["I was charged twice", "", "Someone hacked my account"]})
    out = E.enrich(df, analyzer=FakeAnalyzer()).df
    assert list(out["ticket_id"]) == ["Z", "A", "M"]
    assert out.loc[1, "predicted_category"] is None and out.loc[1, "priority"] is None
    assert out.loc[2, "priority"] == "Critical"
    single = classifier.predict("I was charged twice")
    assert out.loc[0, "predicted_category"] == single.label


def test_enrich_without_model_or_tone(monkeypatch):
    def no_model(*a, **k):
        raise classifier.ModelUnavailableError("missing")
    monkeypatch.setattr(classifier, "predict_frame", no_model)
    from supportiq.sentiment import vader

    def no_tone(*a, **k):
        raise vader.SentimentUnavailableError("no vader")
    monkeypatch.setattr(vader, "analyse_frame", no_tone)
    r = E.enrich(pd.DataFrame({"ticket_id": ["a"], "message": ["I was charged twice"]}))
    assert not r.model_available and not r.tone_available and len(r.notes) == 3
    assert r.df.loc[0, "priority"] == "Medium"   # rules still work


# --------------------------------------------------------------------- export
@pytest.fixture(scope="module")
def export_pair(demo):
    sel = demo.head(200)
    return R.build_export(sel), sel


def test_export_shape_and_reasons(export_pair):
    ex, sel = export_pair
    assert len(ex) == len(sel) and ex["ticket_id"].is_unique
    assert {"predicted_category", "priority", "priority_reasons", "category_label"} <= set(ex)
    raised = ex[ex["priority"].isin(["Medium", "High", "Critical"])]
    assert (raised["priority_reasons"].str.len() > 0).all()   # every raised priority explained


def test_valid_export_has_no_problems(export_pair):
    ex, sel = export_pair
    assert R.validate_export(ex, sel, classifier.load_model(), sample_size=200) == []


@pytest.mark.parametrize("break_it,expect", [
    (lambda e: e.iloc[1:], "Row count"),
    (lambda e: e.assign(ticket_id=["X"] * len(e)), "not unique"),
    (lambda e: e.assign(message=e["message"].iloc[::-1].values), "messages do not match"),
    (lambda e: e.assign(priority=e["priority"].iloc[::-1].values), "Priority for"),
    (lambda e: e.assign(predicted_category=e["predicted_category"].sample(frac=1, random_state=3)
                        .values), "Predicted category for"),
])
def test_validation_catches_misaligned_exports(export_pair, break_it, expect):
    ex, sel = export_pair
    problems = R.validate_export(break_it(ex.copy()), sel, classifier.load_model(),
                                 sample_size=200)
    assert any(expect in p for p in problems), problems


def test_summary_report(demo):
    md = R.summary_markdown(demo, "Summary", "none", ["a note"], "2026-12-03", synthetic=True)
    assert "Synthetic demo data" in md and f"**{len(demo):,}**" in md and "a note" in md
    html = R.markdown_to_html(md, "Summary")
    assert html.startswith("<!DOCTYPE html>") and html.count("<table>") >= 4


def test_report_html_escapes_content():
    html = R.markdown_to_html("# T\n\n| A |\n|---|\n| <script>x</script> |\n", "t")
    assert "<script>" not in html and "&lt;script&gt;" in html


# ------------------------------------------------------------------- versions
def test_data_version_changes_on_edits(tmp_path):
    from supportiq.data import ingestion
    from supportiq.db.repository import TicketRepository
    repo = TicketRepository(tmp_path / "v.db").init()
    v0 = repo.data_version("live")
    r = ingestion.submit_ticket(repo, "My parcel is late")
    v1 = repo.data_version("live")
    repo.update_status("live", r.ticket_id, "Resolved", now=T("2030-01-01"))
    v2 = repo.data_version("live")
    assert v0 != v1 != v2


# ---------------------------------------------------------------- charts (laptop)
class TestCharts:
    @pytest.fixture(autouse=True)
    def _needs_plotly(self):
        pytest.importorskip("plotly")

    def test_all_charts_build(self, demo):
        from supportiq.analytics import charts as C
        vol, unit, _ = M.volume_over_time(demo)
        figs = [C.category_bar(M.category_counts(demo)), C.priority_bar(M.priority_counts(demo)),
                C.tone_bar(M.tone_counts(demo)), C.volume_line(vol, unit),
                C.category_priority_stacked(M.category_priority(demo)),
                C.phrases_bar(M.top_phrases(demo))]
        for f in figs:
            assert len(f.data) >= 1 and f.to_html(full_html=False)

    def test_priority_colours_follow_the_level_not_the_rank(self):
        from supportiq.analytics import charts as C
        pr = pd.DataFrame({"label": ["High", "Low"], "tickets": [3, 1], "share": [0.75, 0.25]})
        colours = list(C.priority_bar(pr).data[0].marker.color)
        assert colours == [C.PRIORITY_COLORS["High"], C.PRIORITY_COLORS["Low"]]

    def test_bar_labels_have_room_and_partial_weeks_are_hollow(self, demo):
        from supportiq.analytics import charts as C
        cat = M.category_counts(demo)
        fig = C.category_bar(cat)
        assert fig.layout.xaxis.range[1] > cat["tickets"].max() * 1.1
        vol, unit, _ = M.volume_over_time(demo)
        colours = list(C.volume_line(vol, unit).data[0].marker.color)
        assert colours[-1] == "#FFFFFF" and colours[0] == C.SERIES

    def test_stacked_chart_has_one_series_per_level(self, demo):
        from supportiq.analytics import charts as C
        fig = C.category_priority_stacked(M.category_priority(demo))
        assert [t.name for t in fig.data] == LEVELS and fig.layout.showlegend
        assert fig.layout.legend.traceorder == "normal"


# ------------------------------------------------------------ incomplete weeks
def test_incomplete_last_week_flagged_and_left_out_of_summary():
    days = pd.date_range("2026-06-01", "2026-08-31", freq="D")
    df = frame([{"ticket_id": str(i), "created_at": d} for i, d in enumerate(days)])
    df = pd.concat([df, frame([{"ticket_id": "late", "created_at": "2026-09-01"}])])
    vol, unit, _ = M.volume_over_time(df)
    assert unit == "week"
    assert vol["is_partial"].iloc[-1] and not vol["is_partial"].iloc[1:-1].any()
    text = M.summary_volume(vol, unit)
    assert "average of 7 per full week" in text and "incomplete" in text


def test_incomplete_first_week_flagged():
    days = pd.date_range("2026-06-03", "2026-09-06", freq="D")  # starts on a Wednesday
    vol, unit, _ = M.volume_over_time(frame([{"ticket_id": str(i), "created_at": d}
                                             for i, d in enumerate(days)]))
    assert vol["is_partial"].iloc[0] and not vol["is_partial"].iloc[-1]


def test_daily_view_has_no_partial_periods(small):
    vol, unit, _ = M.volume_over_time(small)
    assert unit == "day" and not vol["is_partial"].any()


def test_demo_data_last_week_is_incomplete(demo):
    vol, unit, _ = M.volume_over_time(demo)
    assert vol["is_partial"].sum() == 1 and vol["is_partial"].iloc[-1]


# ------------------------------------------------------ empty data (Phase 11)
def test_empty_workspace_runs_through_everything(tmp_path):
    from supportiq.db.repository import TicketRepository
    repo = TicketRepository(tmp_path / "empty.db").init()
    r = E.enrich(repo.list_tickets("live", limit=None), analyzer=FakeAnalyzer())
    df = r.df
    k = M.kpis(df)
    assert k.total == 0 and k.resolution is None
    assert M.category_counts(df).empty and M.top_phrases(df).empty
    vol, _, missing = M.volume_over_time(df)
    assert vol.empty and missing == 0
    assert M.department_table(df) is None and M.category_priority(df).empty
    ex = R.build_export(df)
    assert ex.empty and R.validate_export(ex, df) == []
    assert "Tickets: **0**" in R.summary_markdown(df, "t", "none", [], "now", False)


def test_tickets_without_status_or_dates():
    df = E.enrich(pd.DataFrame({"ticket_id": ["a", "b"],
                                "message": ["it is the", "I was charged twice"],
                                "status": [None, None], "created_at": [None, None],
                                "resolved_at": [None, None]}), analyzer=FakeAnalyzer()).df
    k = M.kpis(df)
    assert (k.open, k.resolved, k.status_not_provided) == (0, 0, 2)
    assert M.volume_over_time(df)[2] == 2
    # a message with only filler words still gets a priority (Low: no problem signals),
    # but no category prediction, because nothing is left to classify
    assert list(df["priority"]) == ["Low", "Medium"]
    assert df.loc[0, "predicted_category"] is None


def test_export_uses_reasons_from_analysis_and_check_catches_wrong_reasons(export_pair):
    ex, sel = export_pair
    assert list(ex["priority_reasons"]) == list(sel["priority_reasons"])
    bad = ex.copy()
    bad["priority_reasons"] = "Made-up reason (+9)"
    problems = R.validate_export(bad, sel, classifier.load_model(), sample_size=200)
    assert any("Priority for" in p for p in problems)


def test_batch_prediction_matches_single_predictions(demo):
    model = classifier.load_model()
    sample = demo.sample(40, random_state=1)
    batch = classifier.predict_frame(sample, model=model)
    for msg, label, conf in zip(sample["message"], batch["predicted_category"], batch["confidence"]):
        single = classifier.predict(msg, model)
        assert single.label == label and single.confidence == pytest.approx(conf)
