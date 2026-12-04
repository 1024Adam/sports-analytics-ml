"""Formatting helpers for prediction CLI output."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime


def format_game_start(
    kickoff: datetime | None, fallback_date: date | None = None
) -> tuple[str, str]:
    """Return the machine-local date and kickoff time, or an explicit unknown kickoff."""
    if kickoff is None or kickoff.utcoffset() is None:
        return fallback_date.isoformat() if fallback_date is not None else "?", "Unknown"
    local = kickoff.astimezone()
    return local.date().isoformat(), local.strftime("%I:%M %p %Z").lstrip("0")


def format_outcome_probabilities(probabilities: Sequence[float]) -> tuple[str, ...]:
    """Color the most likely outcome green and all other probabilities yellow."""
    majority = max(probabilities)
    return tuple(
        f"[{'green' if probability == majority else 'yellow'}]{probability:.1%}"
        f"[/{'green' if probability == majority else 'yellow'}]"
        for probability in probabilities
    )
