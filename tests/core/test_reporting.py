"""Shared scoring report rendering tests."""

from __future__ import annotations

from datetime import UTC, date, datetime

import polars as pl
from rich.console import Console

from sports_ml.core.reporting import render_scored_games_table


def test_scored_games_table_matches_prediction_columns_and_shows_team_codes() -> None:
    console = Console(record=True, width=140)
    rows = pl.DataFrame(
        {
            "game_date": [date(2025, 5, 1), date(2025, 5, 2), date(2025, 5, 3)],
            "start_time_utc": [
                datetime(2025, 5, 1, 16, tzinfo=UTC),
                datetime(2025, 5, 2, 16, tzinfo=UTC),
                datetime(2025, 5, 3, 16, tzinfo=UTC),
            ],
            "home_team": ["TOR", "TOR", "TOR"],
            "away_team": ["BOS", "MTL", "NYR"],
            "home_win_prob": [0.2, 0.3, 0.55],
            "away_win_prob": [0.7, 0.25, 0.3],
            "draw_prob": [0.1, 0.45, 0.15],
            "outcome_1x2": [2, 0, 1],
        }
    )

    render_scored_games_table(
        console,
        rows,
        sport="baseball",
        team="TOR",
        date_col="game_date",
        home_col="home_team",
        away_col="away_team",
        home_prob_col="home_win_prob",
        away_prob_col="away_win_prob",
        draw_prob_col="draw_prob",
        actual_col="outcome_1x2",
        actual_labels={0: "Home", 1: "Draw", 2: "Away"},
    )
    output = console.export_text()

    for column in ("Date / Time (local)", "Matchup", "Prediction", "P(Away)", "P(Home)", "Actual"):
        assert column in output
    assert "BOS @ TOR" in output
    assert "MTL @ TOR" in output
    assert output.count("DRAW") == 2
    assert "P(Draw)" not in output
    header_positions = [
        output.index(column)
        for column in (
            "Date / Time (local)",
            "Matchup",
            "Prediction",
            "P(Away)",
            "P(Home)",
            "Actual",
        )
    ]
    assert header_positions == sorted(header_positions)
    bos_row = next(line for line in output.splitlines() if "BOS @ TOR" in line)
    bos_cells = [cell.strip() for cell in bos_row.split("│") if cell.strip()]
    assert bos_cells[1:] == ["BOS @ TOR", "BOS", "70.0%", "20.0%", "BOS"]
