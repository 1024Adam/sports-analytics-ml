from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from sports_ml.core.formatting import format_game_start, format_outcome_probabilities


@pytest.mark.parametrize(
    ("probabilities", "expected"),
    [
        (
            (0.7, 0.3),
            ("[green]70.0%[/green]", "[yellow]30.0%[/yellow]"),
        ),
        (
            (0.2, 0.55, 0.25),
            ("[yellow]20.0%[/yellow]", "[green]55.0%[/green]", "[yellow]25.0%[/yellow]"),
        ),
        (
            (0.4, 0.4, 0.2),
            ("[green]40.0%[/green]", "[green]40.0%[/green]", "[yellow]20.0%[/yellow]"),
        ),
    ],
)
def test_format_outcome_probabilities_highlights_majority(
    probabilities: tuple[float, ...], expected: tuple[str, ...]
) -> None:
    assert format_outcome_probabilities(probabilities) == expected


@pytest.mark.parametrize(
    ("kickoff", "expected"),
    [
        (datetime(2026, 1, 15, 0, 30, tzinfo=UTC), ("2026-01-14", "7:30 PM EST")),
        (datetime(2026, 7, 15, 0, 30, tzinfo=UTC), ("2026-07-14", "8:30 PM EDT")),
        (datetime(2026, 3, 8, 6, 30, tzinfo=UTC), ("2026-03-08", "1:30 AM EST")),
        (datetime(2026, 3, 8, 7, 30, tzinfo=UTC), ("2026-03-08", "3:30 AM EDT")),
        (None, ("2026-01-15", "Unknown")),
        (datetime(2026, 1, 15, 0, 30), ("2026-01-15", "Unknown")),
    ],
)
@pytest.mark.parametrize("machine_timezone", ["America/New_York"], indirect=True)
def test_game_start_uses_machine_timezone_and_dst_without_guessing_missing_time(
    kickoff: datetime | None, expected: tuple[str, str], machine_timezone: None
) -> None:
    assert format_game_start(kickoff, date(2026, 1, 15)) == expected


@pytest.mark.parametrize(
    ("machine_timezone", "expected"),
    [
        ("UTC", ("2026-07-15", "12:30 AM UTC")),
        ("Asia/Tokyo", ("2026-07-15", "9:30 AM JST")),
    ],
    indirect=["machine_timezone"],
)
def test_game_time_follows_the_machine_not_a_fixed_timezone(
    machine_timezone: None, expected: tuple[str, str]
) -> None:
    assert format_game_start(datetime(2026, 7, 15, 0, 30, tzinfo=UTC)) == expected
