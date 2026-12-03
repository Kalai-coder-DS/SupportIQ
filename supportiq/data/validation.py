"""Validation of ticket CSV files and DataFrames.

Design rules
------------
* Nothing is dropped silently. Every rejected row is returned in ``result.rejected``
  with its original values, its CSV line number and the reasons.
* Errors reject a row (it cannot be analysed safely). Warnings keep the row; where an
  optional value is unusable (e.g. an unparseable date) it is cleared and the original
  value is quoted in the warning.
* File-level errors (unreadable file, missing required columns) stop validation.
"""
from __future__ import annotations

import io
import re
from datetime import datetime
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

import pandas as pd

from supportiq import config
from supportiq.data import schema
from supportiq.data.pii import find_pii

ERROR, WARNING = "error", "warning"
_READABLE_RE = re.compile(r"[^\W_]", re.UNICODE)  # any letter or digit, any script
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


@dataclass
class Issue:
    severity: str
    code: str
    message: str
    csv_line: int | None = None
    ticket_id: str | None = None
    column: str | None = None


@dataclass
class ValidationResult:
    valid: pd.DataFrame
    rejected: pd.DataFrame
    issues: list[Issue] = field(default_factory=list)
    column_mapping: dict[str, str] = field(default_factory=dict)

    @property
    def file_errors(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == ERROR and i.csv_line is None]

    @property
    def ok(self) -> bool:
        """True when the file itself could be processed (rows may still be rejected)."""
        return not self.file_errors

    def issues_frame(self) -> pd.DataFrame:
        cols = ["severity", "code", "message", "csv_line", "ticket_id", "column"]
        frame = pd.DataFrame([asdict(i) for i in self.issues], columns=cols)
        # file-level issues first, then by line number
        return frame.sort_values("csv_line", na_position="first", kind="stable"
                                 ).reset_index(drop=True)

    def summary(self) -> dict:
        row_issues = [i for i in self.issues if i.csv_line is not None]
        return {
            "rows_read": len(self.valid) + len(self.rejected),
            "rows_valid": len(self.valid),
            "rows_rejected": len(self.rejected),
            "file_errors": len(self.file_errors),
            "row_errors": sum(i.severity == ERROR for i in row_issues),
            "warnings": sum(i.severity == WARNING for i in self.issues),
        }


def _empty_result(issues: list[Issue], mapping: dict | None = None) -> ValidationResult:
    return ValidationResult(
        valid=pd.DataFrame(columns=schema.ALL_COLUMNS + ["csv_line"]),
        rejected=pd.DataFrame(columns=["csv_line", "rejection_reasons"]),
        issues=issues,
        column_mapping=mapping or {},
    )


# ------------------------------------------------------------------ reading
def read_ticket_csv(source, max_mb: float | None = None, max_rows: int | None = None
                    ) -> tuple[pd.DataFrame | None, list[Issue]]:
    """Read a CSV from a path, bytes, or file-like object (e.g. a Streamlit upload).

    All cells are read as text so IDs such as ``00123`` keep their leading zeros.
    Returns (DataFrame or None, issues).
    """
    max_mb = config.MAX_UPLOAD_MB if max_mb is None else max_mb
    max_rows = config.MAX_UPLOAD_ROWS if max_rows is None else max_rows
    issues: list[Issue] = []

    try:
        if isinstance(source, (str, Path)):
            raw = Path(source).read_bytes()
        elif isinstance(source, (bytes, bytearray)):
            raw = bytes(source)
        elif hasattr(source, "getvalue"):
            raw = source.getvalue()
        else:
            raw = source.read()
    except OSError as exc:
        return None, [Issue(ERROR, "file_unreadable", f"The file could not be opened: {exc}")]

    if isinstance(raw, str):
        raw = raw.encode("utf-8")
    if len(raw) > max_mb * 1024 * 1024:
        size = len(raw) / 1024 / 1024
        return None, [Issue(ERROR, "file_too_large",
                            f"The file is {size:.1f} MB; the limit is {max_mb:g} MB.")]
    if not raw.strip():
        return None, [Issue(ERROR, "file_empty", "The file is empty.")]

    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
        issues.append(Issue(WARNING, "encoding_fallback",
                            "The file is not UTF-8; it was read as Windows-1252. "
                            "Some special characters may display incorrectly."))

    try:
        df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False,
                         na_filter=False, skipinitialspace=False)
    except pd.errors.EmptyDataError:
        return None, issues + [Issue(ERROR, "file_empty", "The file has no columns or rows.")]
    except (pd.errors.ParserError, ValueError) as exc:
        return None, issues + [Issue(ERROR, "file_not_csv",
                                     f"The file could not be read as CSV: {exc}")]

    # Excel in many countries saves "CSV" with semicolons (or tabs). If the header splits
    # into recognisable SupportIQ columns that way, read it with that separator instead.
    if len(df.columns) == 1:
        header = str(df.columns[0])
        for sep, name in ((";", "semicolons"), ("\t", "tabs")):
            parts = header.split(sep)
            known = {schema.resolve_column(c) for c in parts} - {None}
            if len(parts) > 1 and set(schema.REQUIRED_COLUMNS) <= known:
                try:
                    df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False,
                                     na_filter=False, sep=sep)
                except (pd.errors.ParserError, ValueError):
                    break
                issues.append(Issue(WARNING, "separator_detected",
                                    f"The file uses {name} between columns instead of commas; "
                                    "it was read accordingly."))
                break

    if len(df) > max_rows:
        return None, issues + [Issue(ERROR, "too_many_rows",
                                     f"The file has {len(df):,} rows; the limit is {max_rows:,}. "
                                     "Split it into smaller files.")]
    return df, issues


def validate_csv(source, existing_ids: Iterable[str] | None = None,
                 reference_time: pd.Timestamp | None = None) -> ValidationResult:
    df, issues = read_ticket_csv(source)
    if df is None:
        return _empty_result(issues)
    result = validate_dataframe(df, existing_ids=existing_ids, reference_time=reference_time)
    result.issues = issues + result.issues
    return result


# --------------------------------------------------------------- validating
def _map_columns(df: pd.DataFrame) -> tuple[dict[str, str], list[Issue]]:
    mapping: dict[str, str] = {}
    issues: list[Issue] = []
    seen: dict[str, str] = {}
    for col in df.columns:
        canonical = schema.resolve_column(col)
        if canonical is None:
            issues.append(Issue(WARNING, "unknown_column",
                                f"Column '{col}' is not part of the schema and will be ignored.",
                                column=str(col)))
            continue
        if canonical in seen:
            issues.append(Issue(ERROR, "duplicate_column",
                                f"Columns '{seen[canonical]}' and '{col}' both map to "
                                f"'{canonical}'. Keep only one.", column=canonical))
            continue
        seen[canonical] = str(col)
        mapping[str(col)] = canonical
    return mapping, issues


def _clean_cell(value) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    s = str(value).strip()
    return None if s.lower() in schema.MISSING_TOKENS else s


def _parse_date(value: str) -> pd.Timestamp | None:
    if not schema.ISO_DATE_RE.match(value):
        return None
    try:  # fromisoformat rejects impossible dates such as 2026-02-31
        return pd.Timestamp(datetime.fromisoformat(value))
    except ValueError:
        return None


def validate_dataframe(df: pd.DataFrame, existing_ids: Iterable[str] | None = None,
                       reference_time: pd.Timestamp | None = None) -> ValidationResult:
    """Validate a raw ticket table. See module docstring for the rules."""
    reference_time = reference_time or pd.Timestamp.now()
    existing = {str(x).strip() for x in (existing_ids or [])}

    mapping, issues = _map_columns(df)
    if any(i.severity == ERROR for i in issues):
        return _empty_result(issues, mapping)
    missing = [c for c in schema.REQUIRED_COLUMNS if c not in mapping.values()]
    if missing:
        found = ", ".join(map(str, df.columns)) or "(none)"
        hint = ""
        if len(df.columns) == 1:
            header = str(df.columns[0])
            for sep, name in ((";", "semicolons"), ("\t", "tabs"), ("|", "'|' characters")):
                if sep in header:
                    hint = (f" The file seems to use {name} between columns instead of commas. "
                            "In Excel, use 'Save As → CSV UTF-8 (Comma delimited)'.")
                    break
        issues.append(Issue(ERROR, "missing_required_columns",
                            f"Required column(s) missing: {', '.join(missing)}. "
                            f"Columns found: {found}.{hint}"))
        return _empty_result(issues, mapping)
    if df.empty:
        issues.append(Issue(ERROR, "no_rows", "The file has a header but no ticket rows."))
        return _empty_result(issues, mapping)

    raw = df.reset_index(drop=True)
    work = pd.DataFrame({canon: raw[orig].map(_clean_cell) for orig, canon in mapping.items()})
    for col in schema.ALL_COLUMNS:
        if col not in work:
            work[col] = None
    work = work[schema.ALL_COLUMNS].astype(object)
    work = work.where(work.notna(), None)  # pandas may turn None into NaN; keep None
    work["csv_line"] = range(2, len(work) + 2)  # header is line 1

    errors: dict[int, list[str]] = {}

    rows: list[dict] = work.to_dict("records")

    def err(i: int, code: str, msg: str, column: str | None = None):
        errors.setdefault(i, []).append(msg)
        issues.append(Issue(ERROR, code, msg, rows[i]["csv_line"], rows[i]["ticket_id"], column))

    def warn(i: int, code: str, msg: str, column: str | None = None):
        issues.append(Issue(WARNING, code, msg, rows[i]["csv_line"], rows[i]["ticket_id"],
                            column))

    for i, row in enumerate(rows):
        tid, msg = row["ticket_id"], row["message"]

        # --- ticket_id
        if tid is None:
            err(i, "missing_ticket_id", "Ticket ID is missing.", "ticket_id")
        elif len(tid) > 64 or _CONTROL_RE.search(tid):
            err(i, "invalid_ticket_id", "Ticket ID is longer than 64 characters or contains "
                "control characters.", "ticket_id")
        elif tid in existing:
            err(i, "id_already_exists", f"Ticket ID '{tid}' already exists in the database.",
                "ticket_id")

        # --- message
        if msg is None:
            err(i, "empty_message", "Message is empty (or only a placeholder such as 'N/A').",
                "message")
        elif not _READABLE_RE.search(msg):
            err(i, "no_readable_text", "Message has no letters or numbers to analyse.", "message")
        elif len(msg) > config.MESSAGE_HARD_LIMIT:
            err(i, "message_too_long", f"Message has {len(msg):,} characters; the limit is "
                f"{config.MESSAGE_HARD_LIMIT:,}.", "message")
        elif len(msg) > config.MESSAGE_SOFT_LIMIT:
            warn(i, "message_long", f"Message is very long ({len(msg):,} characters). It will "
                 "be stored in full; analysis may be less reliable.", "message")

        # --- dates
        for col in schema.DATE_COLUMNS:
            val = row[col]
            if val is None:
                continue
            ts = _parse_date(val)
            if ts is None:
                warn(i, "invalid_date", f"{col} '{val}' is not a valid date in YYYY-MM-DD "
                     "[HH:MM[:SS]] format; it was cleared.", col)
                row[col] = None
            elif ts > reference_time + pd.Timedelta(days=1):
                warn(i, "future_date", f"{col} '{val}' is in the future; it was cleared.", col)
                row[col] = None
            else:
                row[col] = ts
        c, r = row["created_at"], row["resolved_at"]
        if c is not None and r is not None and r < c:
            warn(i, "resolved_before_created", f"resolved_at ({r}) is earlier than created_at "
                 f"({c}); resolved_at was cleared.", "resolved_at")
            row["resolved_at"] = None

        # --- status
        s = row["status"]
        if s is not None:
            norm = schema.normalise_status(s)
            if norm is None:
                warn(i, "unknown_status", f"Status '{s}' is not recognised (allowed: "
                     f"{', '.join(schema.STATUSES)}); it was cleared.", "status")
            row["status"] = norm
        s = row["status"]
        if row["resolved_at"] is not None and s not in schema.RESOLVED_STATUSES:
            warn(i, "status_inconsistent", f"Ticket has a resolved_at date but status is "
                 f"'{s}'.", "status")
        if s in schema.RESOLVED_STATUSES and row["resolved_at"] is None:
            warn(i, "missing_resolved_at", f"Status is '{s}' but there is no valid resolved_at "
                 "date; this ticket is excluded from resolution-time figures.", "resolved_at")

        # --- channel (kept as given if unrecognised)
        ch = row["channel"]
        if ch is not None:
            norm = schema.normalise_channel(ch)
            if norm is None:
                warn(i, "unknown_channel", f"Channel '{ch}' is not one of "
                     f"{', '.join(schema.CHANNELS)}; kept as written.", "channel")
            else:
                row["channel"] = norm

        # --- category label
        cat = row["category"]
        if cat is not None:
            norm = schema.normalise_category(cat)
            if norm is None:
                warn(i, "unknown_category", f"Category '{cat}' is not recognised; it was "
                     "cleared (the ticket will still be analysed).", "category")
            row["category"] = norm

        # --- personal data
        for col in ("message", "subject"):
            kinds = sorted({m.kind for m in find_pii(row[col])})
            if kinds:
                warn(i, "possible_personal_data", f"{col} may contain personal data "
                     f"({', '.join(kinds)}). It will be masked before any external AI call.", col)

    work = pd.DataFrame(rows, columns=list(work.columns)).astype(object)
    work = work.where(work.notna(), None)

    # --- duplicate IDs inside the file
    with_id = work[work["ticket_id"].notna()]
    content_cols = schema.ALL_COLUMNS
    for tid, grp in with_id.groupby("ticket_id", sort=False):
        if len(grp) < 2:
            continue
        first = grp.index[0]
        first_line = int(work.at[first, "csv_line"])
        signatures = {tuple(repr(v) for v in row)
                      for row in grp[content_cols].itertuples(index=False)}
        if len(signatures) == 1:
            for i in grp.index[1:]:
                err(i, "exact_duplicate", f"Exact duplicate of line {first_line}; the first "
                    "copy is kept.", "ticket_id")
        else:
            lines = ", ".join(str(int(x)) for x in grp["csv_line"])
            for i in grp.index:
                err(i, "conflicting_duplicate_id", f"Ticket ID '{tid}' is used by different "
                    f"tickets on lines {lines}. Give each ticket a unique ID.", "ticket_id")

    bad = sorted(errors)
    valid = work.drop(index=bad).reset_index(drop=True)
    for col in schema.DATE_COLUMNS:
        valid[col] = pd.to_datetime(valid[col], errors="coerce")

    rejected = raw.loc[bad].copy()
    rejected.insert(0, "csv_line", [int(work.at[i, "csv_line"]) for i in bad])
    rejected["rejection_reasons"] = ["; ".join(errors[i]) for i in bad]
    rejected = rejected.reset_index(drop=True)

    return ValidationResult(valid=valid, rejected=rejected, issues=issues,
                            column_mapping=mapping)
