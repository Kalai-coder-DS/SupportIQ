"""Shared test setup: tag slow tests automatically so a quick run can skip them.

    python -m pytest -q                       # everything
    python -m pytest -q -m "not ui and not slow"   # quick check (seconds)
"""
import pytest

SLOW_FIXTURES = {"trained", "loaded", "export_pair"}


def pytest_collection_modifyitems(items):
    for item in items:
        if item.fspath.basename == "test_app_ui.py":
            item.add_marker(pytest.mark.ui)
        if SLOW_FIXTURES & set(getattr(item, "fixturenames", ())) \
                or "script_runs" in item.name:
            item.add_marker(pytest.mark.slow)
