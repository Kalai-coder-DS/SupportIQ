"""SQLite connection handling and schema.

A new connection is opened for each unit of work. SQLite connections are cheap, and this
avoids sharing one connection across Streamlit's threads. Writes run inside a transaction:
either everything in the block is saved or nothing is.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

SCHEMA_VERSION = 1

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER NOT NULL
);

-- One row per CSV upload, sample load or batch of form submissions.
CREATE TABLE IF NOT EXISTS import_batches (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    workspace     TEXT NOT NULL CHECK (workspace IN ('demo', 'live')),
    source        TEXT NOT NULL CHECK (source IN ('sample', 'upload', 'form')),
    file_name     TEXT,
    rows_read     INTEGER NOT NULL DEFAULT 0,
    rows_imported INTEGER NOT NULL DEFAULT 0,
    rows_rejected INTEGER NOT NULL DEFAULT 0,
    created_at    TEXT NOT NULL
);

-- 'demo' holds only the synthetic sample data; 'live' holds the user's own tickets.
-- The same ticket_id may exist once in each workspace.
CREATE TABLE IF NOT EXISTS tickets (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    workspace      TEXT NOT NULL CHECK (workspace IN ('demo', 'live')),
    ticket_id      TEXT NOT NULL,
    customer_id    TEXT,
    subject        TEXT,
    message        TEXT NOT NULL,          -- original text, never modified
    channel        TEXT,
    department     TEXT,
    created_at     TEXT,                   -- NULL when the upload did not provide it
    status         TEXT,                   -- NULL when the upload did not provide it
    resolved_at    TEXT,
    category_label TEXT,                   -- known label supplied with the data (not a prediction)
    source         TEXT NOT NULL CHECK (source IN ('sample', 'upload', 'form')),
    batch_id       INTEGER REFERENCES import_batches(id),
    content_hash   TEXT NOT NULL,
    ingested_at    TEXT NOT NULL,
    updated_at     TEXT NOT NULL,
    UNIQUE (workspace, ticket_id)
);
CREATE INDEX IF NOT EXISTS idx_tickets_ws_created ON tickets (workspace, created_at);
CREATE INDEX IF NOT EXISTS idx_tickets_ws_status  ON tickets (workspace, status);
CREATE INDEX IF NOT EXISTS idx_tickets_ws_hash    ON tickets (workspace, content_hash);

CREATE TABLE IF NOT EXISTS status_history (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_row_id INTEGER NOT NULL REFERENCES tickets(id) ON DELETE CASCADE,
    old_status    TEXT,
    new_status    TEXT NOT NULL,
    note          TEXT,
    changed_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_history_ticket ON status_history (ticket_row_id);

CREATE TABLE IF NOT EXISTS notes (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_row_id INTEGER NOT NULL REFERENCES tickets(id) ON DELETE CASCADE,
    body          TEXT NOT NULL,
    author        TEXT,
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_notes_ticket ON notes (ticket_row_id);
"""


def connect(db_path: Path | str) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextmanager
def transaction(db_path: Path | str) -> Iterator[sqlite3.Connection]:
    """Open a connection, commit on success, roll back on any error, always close."""
    conn = connect(db_path)
    try:
        conn.execute("BEGIN")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


@contextmanager
def read_only(db_path: Path | str) -> Iterator[sqlite3.Connection]:
    conn = connect(db_path)
    try:
        yield conn
    finally:
        conn.close()


def initialise(db_path: Path | str) -> None:
    """Create the database file and tables if needed. Safe to call on every start."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = connect(path)
    try:
        conn.execute("PRAGMA journal_mode = WAL")  # safer concurrent reads, crash-resilient
        conn.executescript(SCHEMA_SQL)
        row = conn.execute("SELECT version FROM schema_version").fetchone()
        if row is None:
            conn.execute("INSERT INTO schema_version (version) VALUES (?)", (SCHEMA_VERSION,))
        elif row["version"] > SCHEMA_VERSION:
            raise RuntimeError(
                f"Database schema version {row['version']} is newer than this app "
                f"supports ({SCHEMA_VERSION}). Update the app or use a different database file.")
        conn.commit()
    finally:
        conn.close()
