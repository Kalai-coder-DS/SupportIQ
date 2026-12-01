import datetime as dt

import pandas as pd
import pytest

from supportiq import config
from supportiq.data import ingestion
from supportiq.db.repository import TicketRepository

NOW = pd.Timestamp("2026-12-01 10:00:00")


@pytest.fixture
def repo(tmp_path):
    return TicketRepository(tmp_path / "test.db").init()


# ---------------------------------------------------------------- form submissions
def test_valid_submission(repo):
    r = ingestion.submit_ticket(repo, "My order is late", customer_id="C1",
                                channel="Email", now=NOW)
    assert r.ok and r.ticket_id == "WEB-20261201-0001"
    t = repo.get_ticket("live", r.ticket_id)
    assert t["status"] == "Open" and t["source"] == "form"
    assert t["created_at"] == "2026-12-01 10:00:00"


def test_submissions_go_to_live_workspace_only(repo):
    ingestion.submit_ticket(repo, "Hello", now=NOW)
    assert repo.count_tickets("live") == 1 and repo.count_tickets("demo") == 0


@pytest.mark.parametrize("msg", ["", "   ", "N/A", "!!!"])
def test_empty_or_unreadable_submission_rejected(repo, msg):
    r = ingestion.submit_ticket(repo, msg, now=NOW)
    assert not r.ok and r.errors and repo.count_tickets("live") == 0


def test_double_submission_blocked_within_window(repo):
    first = ingestion.submit_ticket(repo, "Charged twice", customer_id="C1", now=NOW)
    second = ingestion.submit_ticket(repo, "charged  TWICE ", customer_id="c1",
                                     now=NOW + pd.Timedelta(minutes=2))
    assert first.ok and not second.ok and second.duplicate_of == first.ticket_id
    assert repo.count_tickets("live") == 1


def test_same_text_allowed_after_window_or_other_customer(repo):
    ingestion.submit_ticket(repo, "Charged twice", customer_id="C1", now=NOW)
    later = ingestion.submit_ticket(repo, "Charged twice", customer_id="C1",
                                    now=NOW + pd.Timedelta(minutes=11))
    other = ingestion.submit_ticket(repo, "Charged twice", customer_id="C2",
                                    now=NOW + pd.Timedelta(minutes=1))
    assert later.ok and other.ok and repo.count_tickets("live") == 3


def test_ticket_ids_increment(repo):
    ids = [ingestion.submit_ticket(repo, f"message {i}", now=NOW).ticket_id for i in range(3)]
    assert ids == ["WEB-20261201-0001", "WEB-20261201-0002", "WEB-20261201-0003"]


def test_past_date_stored_without_invented_time(repo):
    r = ingestion.submit_ticket(repo, "old issue", ticket_date=dt.date(2026, 11, 15), now=NOW)
    assert repo.get_ticket("live", r.ticket_id)["created_at"] == "2026-11-15 00:00:00"


def test_personal_data_warning_returned(repo):
    r = ingestion.submit_ticket(repo, "Email me at a@b.com", now=NOW)
    assert r.ok and any("personal data" in w for w in r.warnings)


# ------------------------------------------------------------------- CSV import
def test_import_messy_file_saves_only_valid_rows(repo):
    result = ingestion.validate_upload(repo, config.MESSY_DEMO_CSV, reference_time=NOW)
    out = ingestion.import_validated(repo, result, file_name="messy.csv")
    assert out.ok and out.imported == 10 and out.rejected == 8
    assert repo.count_tickets("live") == 10
    batch = repo.list_batches("live").iloc[0]
    assert (batch["rows_read"], batch["rows_imported"], batch["rows_rejected"]) == (18, 10, 8)


def test_reimporting_same_file_imports_nothing(repo):
    first = ingestion.validate_upload(repo, config.MESSY_DEMO_CSV, reference_time=NOW)
    ingestion.import_validated(repo, first)
    again = ingestion.validate_upload(repo, config.MESSY_DEMO_CSV, reference_time=NOW)
    assert again.valid.empty
    assert not ingestion.import_validated(repo, again).ok
    assert repo.count_tickets("live") == 10


def test_import_refuses_file_with_file_errors(repo):
    result = ingestion.validate_upload(repo, b"foo,bar\n1,2\n", reference_time=NOW)
    out = ingestion.import_validated(repo, result)
    assert not out.ok and repo.count_tickets("live") == 0


def test_import_preserves_order_and_ids(repo):
    csv = b"ticket_id,message\nZ9,first\nA1,second\n007,third\n"
    ingestion.import_validated(repo, ingestion.validate_upload(repo, csv, reference_time=NOW))
    assert repo.existing_ticket_ids("live") == {"Z9", "A1", "007"}
    assert repo.get_ticket("live", "007")["message"] == "third"


def test_known_category_kept_as_label(repo):
    csv = b"ticket_id,message,category\nT1,where is my parcel,Delivery\n"
    ingestion.import_validated(repo, ingestion.validate_upload(repo, csv, reference_time=NOW))
    assert repo.get_ticket("live", "T1")["category_label"] == "Delivery and Shipping"


# --------------------------------------------------------------------- demo data
def test_load_demo_data_is_idempotent(repo):
    first = ingestion.load_demo_data(repo)
    second = ingestion.load_demo_data(repo)
    assert first.ok and first.imported == 3000
    assert second.ok and second.imported == 0
    assert repo.count_tickets("demo") == 3000 and repo.count_tickets("live") == 0


def test_demo_replace(repo):
    ingestion.load_demo_data(repo)
    again = ingestion.load_demo_data(repo, replace=True)
    assert again.imported == 3000 and repo.count_tickets("demo") == 3000


def test_demo_missing_file(repo, tmp_path):
    out = ingestion.load_demo_data(repo, path=tmp_path / "nope.csv")
    assert not out.ok and repo.count_tickets("demo") == 0
