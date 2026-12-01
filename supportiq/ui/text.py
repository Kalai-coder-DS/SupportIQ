"""Text helpers that do not depend on Streamlit (so they can be unit-tested)."""
from __future__ import annotations

_MD_SPECIAL = "\\`*_{}[]<>()#+-.!|~"


def escape_md(text) -> str:
    """Escape Markdown so user text is shown literally."""
    return "".join("\\" + ch if ch in _MD_SPECIAL else ch for ch in str(text))
