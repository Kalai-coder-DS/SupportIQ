"""All reads and writes of ticket records. The UI never writes SQL directly."""
from __future__ import annotations

import hashlib
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from supportiq.data import schema
from supportiq.db.database import initialise, read_only, transaction

WORKSPACES = ("demo", "live")
SOURCES = ("sample", "upload", "form")
MAX_NOTE_CHARS = 2000

TICKET_COLUMNS = ["ticket_id", "customer_id", "subject", "message", "channel", "department",
                  "created_at", "status", "resolved_at", "category_label", "source",
                  "batch_id", "ingested_at", "updated_at"]


class DuplicateTicketError(Exception):
    """Raised when an insert would create a ticket ID that already exists."""


class TicketNotFoundError(Exception):
    pass


def now_str(now: pd.Timestamp | None = None) -> str:
    return (now or pd.Timestamp.now()).strftime("%Y-%m-%d %H:%M:%S")


def _ts_or_none(value) -> str | None:
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    return pd.Timestamp(value).strftime("%Y-%m-%d %H:%M:%S")


def _text_or_none(value) -> str | None:
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    s = str(value).strip()
    return s or None


def content_hash(message: str, customer_id: str | None = None, subject: str | None = None) -> str:
    """Fingerprint used to catch the same ticket being submitted twice."""
    def norm(s):
        s = _text_or_none(s) or ""
        return re.sub(r"\s+", " ", s.lower())
    raw = "\x1f".join([norm(customer_id), norm(subject), norm(message)])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _check_workspace(workspace: str) -> None:
    if workspace not in WORKSPACES:
        raise ValueError(f"Unknown workspace '{workspace}'. Use one of {WORKSPACES}.")


@dataclass
class BatchResult:
    batch_id: int
    imported: int


class TicketRepository:
    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)

    def init(self) -> "TicketRepository":
        initialise(self.db_path)
        return self

    # ------------------------------------------------------------- inserts
    def insert_tickets(self, df: pd.DataFrame, workspace: str, source: str,
                       file_name: str | None = None, rows_read: int | None = None,
                       rows_rejected: int = 0, now: pd.Timestamp | None = None) -> BatchResult:
        """Insert validated tickets in ONE transaction.

        ``df`` must be the ``valid`` frame from validation. If any ticket ID already exists,
        nothing is saved and DuplicateTicketError is raised.
        """
        _check_workspace(workspace)
        if source not in SOURCES:
            raise ValueError(f"Unknown source '{source}'.")
        stamp = now_str(now)
        records = []
        for row in df.to_dict("records"):
            message = _text_or_none(row.get("message"))
            ticket_id = _text_or_none(row.get("ticket_id"))
            if not message or not ticket_id:
                raise ValueError("Every ticket needs a ticket_id and a message; validate first.")
            records.append((
                workspace, ticket_id, _text_or_none(row.get("customer_id")),
                _text_or_none(row.get("subject")), message,
                _text_or_none(row.get("channel")), _text_or_none(row.get("department")),
                _ts_or_none(row.get("created_at")), _text_or_none(row.get("status")),
                _ts_or_none(row.get("resolved_at")), _text_or_none(row.get("category")),
                source, None,
                content_hash(message, _text_or_none(row.get("customer_id")),
                             _text_or_none(row.get("subject"))),
                stamp, stamp,
            ))

        try:
            with transaction(self.db_path) as conn:
                cur = conn.execute(
                    "INSERT INTO import_batches (workspace, source, file_name, rows_read, "
                    "rows_imported, rows_rejected, created_at) VALUES (?,?,?,?,?,?,?)",
                    (workspace, source, file_name,
                     rows_read if rows_read is not None else len(records) + rows_rejected,
                     len(records), rows_rejected, stamp))
                batch_id = cur.lastrowid
                records = [r[:12] + (batch_id,) + r[13:] for r in records]
                conn.executemany(
                    "INSERT INTO tickets (workspace, ticket_id, customer_id, subject, message, "
                    "channel, department, created_at, status, resolved_at, category_label, "
                    "source, batch_id, content_hash, ingested_at, updated_at) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", records)
        except sqlite3.IntegrityError as exc:
            if "UNIQUE" in str(exc):
                raise DuplicateTicketError(
                    "One or more ticket IDs already exist in this workspace. Nothing was "
                    "saved.") from exc
            raise
        return BatchResult(batch_id=batch_id, imported=len(records))

    # --------------------------------------------------------------- reads
    def existing_ticket_ids(self, workspace: str) -> set[str]:
        _check_workspace(workspace)
        with read_only(self.db_path) as conn:
            rows = conn.execute("SELECT ticket_id FROM tickets WHERE workspace = ?",
                                (workspace,)).fetchall()
        return {r["ticket_id"] for r in rows}

    def find_recent_duplicate(self, workspace: str, hash_value: str, since: str) -> str | None:
        with read_only(self.db_path) as conn:
            row = conn.execute(
                "SELECT ticket_id FROM tickets WHERE workspace = ? AND content_hash = ? "
                "AND ingested_at >= ? ORDER BY ingested_at DESC LIMIT 1",
                (workspace, hash_value, since)).fetchone()
        return row["ticket_id"] if row else None

    def count_tickets(self, workspace: str) -> int:
        _check_workspace(workspace)
        with read_only(self.db_path) as conn:
            return conn.execute("SELECT COUNT(*) FROM tickets WHERE workspace = ?",
                                (workspace,)).fetchone()[0]

    def count_tickets_with_prefix(self, workspace: str, prefix: str) -> int:
        with read_only(self.db_path) as conn:
            return conn.execute(
                "SELECT COUNT(*) FROM tickets WHERE workspace = ? AND ticket_id LIKE ? ESCAPE '\\'",
                (workspace, prefix.replace("%", r"\%").replace("_", r"\_") + "%")).fetchone()[0]

    def data_version(self, workspace: str) -> tuple:
        """Changes whenever tickets in the workspace are added, edited or removed."""
        _check_workspace(workspace)
        with read_only(self.db_path) as conn:
            row = conn.execute("SELECT COUNT(*), MAX(updated_at), MAX(id), "
                               "(SELECT COUNT(*) FROM status_history) FROM tickets "
                               "WHERE workspace = ?", (workspace,)).fetchone()
        return tuple(row)

    def get_ticket(self, workspace: str, ticket_id: str) -> dict | None:
        _check_workspace(workspace)
        with read_only(self.db_path) as conn:
            row = conn.execute("SELECT * FROM tickets WHERE workspace = ? AND ticket_id = ?",
                               (workspace, ticket_id)).fetchone()
        return dict(row) if row else None

    def list_tickets(self, workspace: str, search: str | None = None,
                     statuses: list[str] | None = None, channels: list[str] | None = None,
                     date_from=None, date_to=None, include_missing_status: bool = True,
                     limit: int | None = 1000) -> pd.DataFrame:
        """Filtered ticket list, newest first. Filters combine with AND."""
        _check_workspace(workspace)
        where, params = ["workspace = ?"], [workspace]
        if search and search.strip():
            like = "%" + search.strip().lower().replace("\\", "\\\\").replace("%", r"\%") \
                .replace("_", r"\_") + "%"
            where.append("(lower(ticket_id) LIKE ? ESCAPE '\\' OR lower(coalesce(customer_id,'')) "
                         "LIKE ? ESCAPE '\\' OR lower(coalesce(subject,'')) LIKE ? ESCAPE '\\' "
                         "OR lower(message) LIKE ? ESCAPE '\\')")
            params += [like] * 4
        if statuses:
            clause = f"status IN ({','.join('?' * len(statuses))})"
            if include_missing_status and "Not provided" in statuses:
                clause = f"({clause} OR status IS NULL)"
            where.append(clause)
            params += list(statuses)
        if channels:
            where.append(f"channel IN ({','.join('?' * len(channels))})")
            params += list(channels)
        if date_from is not None:
            where.append("created_at >= ?")
            params.append(pd.Timestamp(date_from).strftime("%Y-%m-%d 00:00:00"))
        if date_to is not None:
            where.append("created_at <= ?")
            params.append(pd.Timestamp(date_to).strftime("%Y-%m-%d 23:59:59"))
        sql = (f"SELECT {', '.join(TICKET_COLUMNS)} FROM tickets WHERE {' AND '.join(where)} "
               "ORDER BY coalesce(created_at, ingested_at) DESC, id DESC")
        if limit:
            sql += f" LIMIT {int(limit)}"
        with read_only(self.db_path) as conn:
            return pd.read_sql_query(sql, conn, params=params)

    def count_matching(self, workspace: str, **filters) -> int:
        return len(self.list_tickets(workspace, limit=None, **filters))

    def distinct_values(self, workspace: str, column: str) -> list[str]:
        if column not in {"channel", "status", "department", "category_label", "source"}:
            raise ValueError(column)
        with read_only(self.db_path) as conn:
            rows = conn.execute(
                f"SELECT DISTINCT {column} AS v FROM tickets WHERE workspace = ? "
                f"AND {column} IS NOT NULL ORDER BY v", (workspace,)).fetchall()
        return [r["v"] for r in rows]

    def workspace_summary(self, workspace: str) -> dict:
        with read_only(self.db_path) as conn:
            by_source = dict(conn.execute(
                "SELECT source, COUNT(*) FROM tickets WHERE workspace = ? GROUP BY source",
                (workspace,)).fetchall())
            batches = conn.execute("SELECT COUNT(*) FROM import_batches WHERE workspace = ?",
                                   (workspace,)).fetchone()[0]
        return {"total": sum(by_source.values()), "by_source": by_source, "batches": batches}

    def list_batches(self, workspace: str) -> pd.DataFrame:
        with read_only(self.db_path) as conn:
            return pd.read_sql_query(
                "SELECT id, source, file_name, rows_read, rows_imported, rows_rejected, "
                "created_at FROM import_batches WHERE workspace = ? ORDER BY id DESC",
                conn, params=[workspace])

    # ---------------------------------------------------- status and notes
    def _row_id(self, conn, workspace: str, ticket_id: str) -> sqlite3.Row:
        row = conn.execute("SELECT id, status, resolved_at FROM tickets WHERE workspace = ? "
                           "AND ticket_id = ?", (workspace, ticket_id)).fetchone()
        if row is None:
            raise TicketNotFoundError(f"Ticket '{ticket_id}' was not found.")
        return row

    def update_status(self, workspace: str, ticket_id: str, new_status: str,
                      note: str | None = None, now: pd.Timestamp | None = None) -> bool:
        """Change status and record it in the history. Returns False if unchanged.

        Moving to Resolved/Closed sets resolved_at (if not already set). Re-opening a
        resolved ticket clears resolved_at so resolution times stay truthful.
        """
        _check_workspace(workspace)
        if new_status not in schema.STATUSES:
            raise ValueError(f"Status must be one of {schema.STATUSES}.")
        stamp = now_str(now)
        with transaction(self.db_path) as conn:
            row = self._row_id(conn, workspace, ticket_id)
            old = row["status"]
            if old == new_status:
                return False
            resolved_at = row["resolved_at"]
            if new_status in schema.RESOLVED_STATUSES:
                resolved_at = resolved_at or stamp
            else:
                resolved_at = None
            conn.execute("UPDATE tickets SET status = ?, resolved_at = ?, updated_at = ? "
                         "WHERE id = ?", (new_status, resolved_at, stamp, row["id"]))
            conn.execute("INSERT INTO status_history (ticket_row_id, old_status, new_status, "
                         "note, changed_at) VALUES (?,?,?,?,?)",
                         (row["id"], old, new_status, _text_or_none(note), stamp))
        return True

    def add_note(self, workspace: str, ticket_id: str, body: str, author: str | None = None,
                 now: pd.Timestamp | None = None) -> None:
        _check_workspace(workspace)
        body = (body or "").strip()
        if not body:
            raise ValueError("The note is empty.")
        if len(body) > MAX_NOTE_CHARS:
            raise ValueError(f"Notes are limited to {MAX_NOTE_CHARS:,} characters.")
        stamp = now_str(now)
        with transaction(self.db_path) as conn:
            row = self._row_id(conn, workspace, ticket_id)
            conn.execute("INSERT INTO notes (ticket_row_id, body, author, created_at) "
                         "VALUES (?,?,?,?)", (row["id"], body, _text_or_none(author), stamp))
            conn.execute("UPDATE tickets SET updated_at = ? WHERE id = ?", (stamp, row["id"]))

    def get_notes(self, workspace: str, ticket_id: str) -> pd.DataFrame:
        with read_only(self.db_path) as conn:
            return pd.read_sql_query(
                "SELECT n.body, n.author, n.created_at FROM notes n JOIN tickets t "
                "ON t.id = n.ticket_row_id WHERE t.workspace = ? AND t.ticket_id = ? "
                "ORDER BY n.id DESC", conn, params=[workspace, ticket_id])

    def get_status_history(self, workspace: str, ticket_id: str) -> pd.DataFrame:
        with read_only(self.db_path) as conn:
            return pd.read_sql_query(
                "SELECT h.old_status, h.new_status, h.note, h.changed_at FROM status_history h "
                "JOIN tickets t ON t.id = h.ticket_row_id WHERE t.workspace = ? "
                "AND t.ticket_id = ? ORDER BY h.id DESC", conn, params=[workspace, ticket_id])

    # -------------------------------------------------------------- delete
    def delete_workspace(self, workspace: str) -> int:
        """Delete every ticket (and its notes/history/batches) in a workspace."""
        _check_workspace(workspace)
        with transaction(self.db_path) as conn:
            n = conn.execute("DELETE FROM tickets WHERE workspace = ?", (workspace,)).rowcount
            conn.execute("DELETE FROM import_batches WHERE workspace = ?", (workspace,))
        return n
