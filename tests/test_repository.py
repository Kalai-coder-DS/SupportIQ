import pandas as pd
import pytest

from supportiq.db.database import initialise
from supportiq.db.repository import (DuplicateTicketError, TicketNotFoundError,
                                     TicketRepository, content_hash)

T0 = pd.Timestamp("2026-11-20 10:00:00")


@pytest.fixture
def repo(tmp_path):
    return TicketRepository(tmp_path / "test.db").init()


def frame(*rows):
    base = {"customer_id": None, "subject": None, "channel": None, "department": None,
            "created_at": None, "status": None, "resolved_at": None, "category": None}
    return pd.DataFrame([{**base, **r} for r in rows])


def test_init_is_idempotent(tmp_path):
    path = tmp_path / "x.db"
    initialise(path)
    initialise(path)
    assert TicketRepository(path).count_tickets("live") == 0


def test_insert_and_read_back(repo):
    repo.insert_tickets(frame({"ticket_id": "T1", "message": "Order late", "status": "Open",
                               "created_at": pd.Timestamp("2026-11-01 09:30")}),
                        "live", "upload", now=T0)
    t = repo.get_ticket("live", "T1")
    assert t["message"] == "Order late" and t["status"] == "Open"
    assert t["created_at"] == "2026-11-01 09:30:00" and t["source"] == "upload"


def test_missing_values_stored_as_null_not_invented(repo):
    repo.insert_tickets(frame({"ticket_id": "T1", "message": "Hi"}), "live", "upload")
    t = repo.get_ticket("live", "T1")
    assert t["status"] is None and t["created_at"] is None and t["channel"] is None


def test_workspaces_are_separate(repo):
    repo.insert_tickets(frame({"ticket_id": "T1", "message": "demo"}), "demo", "sample")
    repo.insert_tickets(frame({"ticket_id": "T1", "message": "live"}), "live", "upload")
    assert repo.get_ticket("demo", "T1")["message"] == "demo"
    assert repo.get_ticket("live", "T1")["message"] == "live"
    assert repo.existing_ticket_ids("live") == {"T1"}
    assert len(repo.list_tickets("live")) == 1


def test_duplicate_insert_rolls_back_whole_batch(repo):
    repo.insert_tickets(frame({"ticket_id": "T1", "message": "a"}), "live", "upload")
    with pytest.raises(DuplicateTicketError):
        repo.insert_tickets(frame({"ticket_id": "T2", "message": "b"},
                                  {"ticket_id": "T1", "message": "c"}), "live", "upload")
    assert repo.existing_ticket_ids("live") == {"T1"}  # T2 not half-saved
    assert len(repo.list_batches("live")) == 1        # failed batch not recorded


def test_batch_recorded(repo):
    b = repo.insert_tickets(frame({"ticket_id": "T1", "message": "a"}), "live", "upload",
                            file_name="f.csv", rows_read=3, rows_rejected=2)
    batches = repo.list_batches("live")
    assert b.imported == 1
    assert batches.iloc[0][["file_name", "rows_read", "rows_imported", "rows_rejected"]] \
        .tolist() == ["f.csv", 3, 1, 2]


def test_rejects_unknown_workspace_or_source(repo):
    with pytest.raises(ValueError):
        repo.insert_tickets(frame({"ticket_id": "T1", "message": "a"}), "prod", "upload")
    with pytest.raises(ValueError):
        repo.insert_tickets(frame({"ticket_id": "T1", "message": "a"}), "live", "email")


def test_persists_across_new_repository_instances(tmp_path):
    path = tmp_path / "p.db"
    TicketRepository(path).init().insert_tickets(frame({"ticket_id": "T1", "message": "a"}),
                                                 "live", "upload")
    again = TicketRepository(path).init()  # simulates an app restart
    assert again.get_ticket("live", "T1")["message"] == "a"


def test_unicode_and_long_text_round_trip(repo):
    msg = "Order 😊 नहीं आया — " + "x" * 6000
    repo.insert_tickets(frame({"ticket_id": "T1", "message": msg}), "live", "upload")
    assert repo.get_ticket("live", "T1")["message"] == msg


# ------------------------------------------------------------------- filtering
@pytest.fixture
def filled(repo):
    repo.insert_tickets(frame(
        {"ticket_id": "A1", "message": "Refund not received", "status": "Open",
         "channel": "Email", "customer_id": "CUST-1", "created_at": pd.Timestamp("2026-11-01")},
        {"ticket_id": "A2", "message": "App crashes", "status": "Resolved",
         "channel": "Chat", "created_at": pd.Timestamp("2026-11-10"),
         "resolved_at": pd.Timestamp("2026-11-11")},
        {"ticket_id": "A3", "message": "100% wrong_charge", "status": None, "channel": "Email"},
    ), "live", "upload")
    return repo


def test_search_matches_message_id_and_customer(filled):
    assert filled.list_tickets("live", search="refund")["ticket_id"].tolist() == ["A1"]
    assert filled.list_tickets("live", search="a2")["ticket_id"].tolist() == ["A2"]
    assert filled.list_tickets("live", search="cust-1")["ticket_id"].tolist() == ["A1"]


def test_search_treats_wildcards_literally(filled):
    assert filled.list_tickets("live", search="100%")["ticket_id"].tolist() == ["A3"]
    assert filled.list_tickets("live", search="a_p").empty  # would match "app" if _ were a wildcard


def test_status_filter_including_not_provided(filled):
    assert filled.list_tickets("live", statuses=["Open"])["ticket_id"].tolist() == ["A1"]
    got = set(filled.list_tickets("live", statuses=["Open", "Not provided"])["ticket_id"])
    assert got == {"A1", "A3"}


def test_channel_and_date_filters_combine(filled):
    got = filled.list_tickets("live", channels=["Email"], date_from="2026-10-01",
                              date_to="2026-11-05")
    assert got["ticket_id"].tolist() == ["A1"]


def test_no_match_returns_empty_frame(filled):
    assert filled.list_tickets("live", search="nothing like this").empty


def test_limit_and_count(filled):
    assert len(filled.list_tickets("live", limit=2)) == 2
    assert filled.count_matching("live") == 3


# ------------------------------------------------------------ status and notes
def test_status_change_sets_and_clears_resolved_at(filled):
    t = pd.Timestamp("2026-11-21 12:00")
    assert filled.update_status("live", "A1", "Resolved", note="fixed", now=t)
    assert filled.get_ticket("live", "A1")["resolved_at"] == "2026-11-21 12:00:00"
    assert filled.update_status("live", "A1", "Open", now=t)  # re-opened
    assert filled.get_ticket("live", "A1")["resolved_at"] is None
    hist = filled.get_status_history("live", "A1")
    assert hist["new_status"].tolist() == ["Open", "Resolved"]
    assert hist.iloc[1]["note"] == "fixed"


def test_existing_resolved_at_kept_when_closing(filled):
    filled.update_status("live", "A2", "Closed")
    assert filled.get_ticket("live", "A2")["resolved_at"] == "2026-11-11 00:00:00"


def test_same_status_is_noop(filled):
    assert filled.update_status("live", "A1", "Open") is False
    assert filled.get_status_history("live", "A1").empty


def test_invalid_status_and_missing_ticket(filled):
    with pytest.raises(ValueError):
        filled.update_status("live", "A1", "Done")
    with pytest.raises(TicketNotFoundError):
        filled.update_status("live", "NOPE", "Open")


def test_notes(filled):
    filled.add_note("live", "A1", "  Called the customer  ", author="Kalai")
    notes = filled.get_notes("live", "A1")
    assert notes.iloc[0]["body"] == "Called the customer" and notes.iloc[0]["author"] == "Kalai"
    with pytest.raises(ValueError):
        filled.add_note("live", "A1", "   ")
    with pytest.raises(ValueError):
        filled.add_note("live", "A1", "x" * 2001)


def test_delete_workspace_cascades(filled):
    filled.add_note("live", "A1", "note")
    filled.update_status("live", "A1", "Closed")
    assert filled.delete_workspace("live") == 3
    assert filled.count_tickets("live") == 0 and filled.list_batches("live").empty


def test_content_hash_ignores_case_and_spacing():
    assert content_hash("Order  LATE ", "c1") == content_hash("order late", "C1")
    assert content_hash("order late", "c1") != content_hash("order late", "c2")
