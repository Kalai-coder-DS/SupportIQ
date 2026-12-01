"""Getting tickets into the database: single form submissions, CSV imports and demo data.

Rules
-----
* Form submissions and CSV uploads always go to the 'live' workspace (the user's own data).
  The 'demo' workspace only ever contains the synthetic sample dataset.
* Everything passes through the same validator used for CSV files.
* The same message from the same customer submitted twice within
  DUPLICATE_WINDOW_MINUTES is treated as an accidental double submission.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from supportiq import config
from supportiq.data.validation import Issue, ValidationResult, validate_csv, validate_dataframe
from supportiq.db.repository import (DuplicateTicketError, TicketRepository, content_hash,
                                     now_str)

LIVE, DEMO = "live", "demo"
DUPLICATE_WINDOW_MINUTES = 10


@dataclass
class SubmitResult:
    ok: bool
    ticket_id: str | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    duplicate_of: str | None = None


@dataclass
class ImportResult:
    ok: bool
    imported: int = 0
    rejected: int = 0
    batch_id: int | None = None
    message: str = ""


def next_form_ticket_id(repo: TicketRepository, now: pd.Timestamp) -> str:
    prefix = f"WEB-{now:%Y%m%d}-"
    n = repo.count_tickets_with_prefix(LIVE, prefix) + 1
    existing = repo.existing_ticket_ids(LIVE)
    while f"{prefix}{n:04d}" in existing:
        n += 1
    return f"{prefix}{n:04d}"


def submit_ticket(repo: TicketRepository, message: str, customer_id: str | None = None,
                  subject: str | None = None, channel: str | None = None,
                  department: str | None = None, ticket_date: dt.date | None = None,
                  now: pd.Timestamp | None = None) -> SubmitResult:
    """Validate and save one ticket typed into the form."""
    now = now or pd.Timestamp.now().floor("s")
    if ticket_date is None or ticket_date == now.date():
        created = now  # submitted today: use the actual submission time
    else:
        created = pd.Timestamp(ticket_date)  # a past date: stored at 00:00 (no time known)

    dup = repo.find_recent_duplicate(
        LIVE, content_hash(message or "", customer_id, subject),
        now_str(now - pd.Timedelta(minutes=DUPLICATE_WINDOW_MINUTES)))
    if dup:
        return SubmitResult(False, errors=[
            f"This looks like a repeat of ticket {dup}, submitted in the last "
            f"{DUPLICATE_WINDOW_MINUTES} minutes. It was not saved again."], duplicate_of=dup)

    ticket_id = next_form_ticket_id(repo, now)
    row = pd.DataFrame([{
        "ticket_id": ticket_id, "message": message, "customer_id": customer_id,
        "subject": subject, "channel": channel, "department": department,
        "created_at": created.strftime("%Y-%m-%d %H:%M:%S"), "status": "Open",
    }]).astype(object)
    result = validate_dataframe(row, existing_ids=repo.existing_ticket_ids(LIVE),
                                reference_time=now)
    errors = [i.message for i in result.issues if i.severity == "error"]
    warnings = [i.message for i in result.issues if i.severity == "warning"]
    if errors or result.valid.empty:
        return SubmitResult(False, errors=errors or ["The ticket could not be validated."],
                            warnings=warnings)
    try:
        repo.insert_tickets(result.valid, LIVE, "form", rows_read=1, now=now)
    except DuplicateTicketError:
        return SubmitResult(False, errors=["A ticket with this ID was just created. "
                                           "Please submit again."])
    return SubmitResult(True, ticket_id=ticket_id, warnings=warnings)


def validate_upload(repo: TicketRepository, source, reference_time=None) -> ValidationResult:
    """Validate an uploaded file against the schema AND the IDs already saved."""
    return validate_csv(source, existing_ids=repo.existing_ticket_ids(LIVE),
                        reference_time=reference_time)


def import_validated(repo: TicketRepository, result: ValidationResult,
                     file_name: str | None = None) -> ImportResult:
    """Save the valid rows of an already-validated upload as one batch."""
    if not result.ok:
        return ImportResult(False, message="The file has errors that stop it being imported.")
    if result.valid.empty:
        return ImportResult(False, rejected=len(result.rejected),
                            message="There are no valid rows to import.")
    rows_read = len(result.valid) + len(result.rejected)
    try:
        batch = repo.insert_tickets(result.valid, LIVE, "upload", file_name=file_name,
                                    rows_read=rows_read, rows_rejected=len(result.rejected))
    except DuplicateTicketError as exc:
        return ImportResult(False, message=f"{exc} Re-check the file and try again.")
    return ImportResult(True, imported=batch.imported, rejected=len(result.rejected),
                        batch_id=batch.batch_id,
                        message=f"Imported {batch.imported:,} ticket(s).")


def load_demo_data(repo: TicketRepository, path: Path | None = None,
                   replace: bool = False) -> ImportResult:
    """Load the synthetic sample dataset into the 'demo' workspace (idempotent)."""
    path = Path(path or config.SAMPLE_TICKETS_CSV)
    if not path.exists():
        return ImportResult(False, message=f"Sample file not found: {path.name}. Run "
                            "'python scripts/build_sample_data.py' first.")
    existing = repo.count_tickets(DEMO)
    if existing and not replace:
        return ImportResult(True, imported=0, message=f"Demo data is already loaded "
                            f"({existing:,} tickets).")
    if replace:
        repo.delete_workspace(DEMO)
    result = validate_csv(path, reference_time=pd.Timestamp("2026-12-01 09:00"))
    if not result.ok or len(result.rejected):
        return ImportResult(False, message="The sample file failed validation. Rebuild it "
                            "with 'python scripts/build_sample_data.py'.")
    batch = repo.insert_tickets(result.valid, DEMO, "sample", file_name=path.name,
                                rows_read=len(result.valid))
    return ImportResult(True, imported=batch.imported, batch_id=batch.batch_id,
                        message=f"Loaded {batch.imported:,} synthetic demo tickets.")


def issues_for_download(issues: list[Issue]) -> pd.DataFrame:
    from dataclasses import asdict
    return pd.DataFrame([asdict(i) for i in issues])
