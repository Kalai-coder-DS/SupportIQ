"""Central configuration. All paths are relative to the project root (no absolute paths)."""
from __future__ import annotations

import os
from pathlib import Path

try:  # optional: load .env if python-dotenv is installed
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
SAMPLE_DIR = DATA_DIR / "sample"
RAW_DIR = DATA_DIR / "raw"
EVAL_DIR = DATA_DIR / "eval"
DOCS_DIR = PROJECT_ROOT / "docs"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

SAMPLE_TICKETS_CSV = SAMPLE_DIR / "sample_tickets.csv"
UPLOAD_TEMPLATE_CSV = SAMPLE_DIR / "upload_template.csv"
MESSY_DEMO_CSV = SAMPLE_DIR / "messy_tickets_demo.csv"

DB_PATH = PROJECT_ROOT / os.getenv("SUPPORTIQ_DB_PATH", "db/supportiq.db")

RANDOM_SEED = 42

# Upload limits
MAX_UPLOAD_MB = float(os.getenv("SUPPORTIQ_MAX_UPLOAD_MB", "25"))
MAX_UPLOAD_ROWS = int(os.getenv("SUPPORTIQ_MAX_UPLOAD_ROWS", "50000"))

# Message length limits (characters)
MESSAGE_SOFT_LIMIT = 5_000   # warning above this
MESSAGE_HARD_LIMIT = 20_000  # row rejected above this
