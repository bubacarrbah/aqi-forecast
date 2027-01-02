"""Regression tests for target-date-aware forecast actual refresh."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from src.api.routes.history import target_is_due


def test_target_remains_not_due_before_target_cutoff() -> None:
    now = datetime(2026, 9, 29, 22, 59, tzinfo=ZoneInfo("Asia/Kolkata"))
    assert not target_is_due("2026-09-30", now)


def test_target_is_due_after_target_2300_cutoff() -> None:
    now = datetime(2026, 9, 30, 23, 1, tzinfo=ZoneInfo("Asia/Kolkata"))
    assert target_is_due("2026-09-30", now)
