"""Tests for the pregame player-impact reporting contract."""

from __future__ import annotations

import polars as pl
import pytest

from sports_ml.core.errors import UserInputError
from sports_ml.core.modeling.player_report import build_player_impact_report


def _snapshot() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "player_id": ["1", "1", "2", "2", "3"],
            "player_name": ["Alice", "Alice", "Bob", "Bob", "Cara"],
            "team": ["AAA", "AAA", "BBB", "BBB", "BBB"],
            "position": ["FWD", "FWD", "FWD", "FWD", "DEF"],
            "pregame_team_win_prob": [0.58, 0.62, 0.51, 0.55, 0.50],
            "replacement_team_win_prob": [0.52, 0.57, 0.50, 0.53, None],
            "availability": ["CONFIRMED", "CONFIRMED", "PROJECTED", "PROJECTED", "PROJECTED"],
        }
    )


def test_ranking_calculation_filters_and_counts() -> None:
    report = build_player_impact_report(
        _snapshot(),
        sport="soccer",
        position="FWD",
        team="BBB",
    )

    assert report.team == "BBB"
    assert len(report.rows) == 1
    assert report.rows[0].player_name == "Bob"
    assert report.rows[0].eligible_games == 2
    assert report.rows[0].average_change_pp == pytest.approx(1.5)
    assert report.rows[0].availability == "PROJECTED"


def test_empty_result_is_a_clear_usage_error() -> None:
    with pytest.raises(UserInputError, match="No eligible pregame"):
        build_player_impact_report(
            _snapshot(),
            sport="soccer",
            position="GKP",
        )


def test_missing_pregame_snapshots_are_excluded_not_filled() -> None:
    snapshot = pl.DataFrame(
        {
            "player_id": ["3", "3"],
            "player_name": ["Cara", "Cara"],
            "team": ["BBB", "BBB"],
            "position": ["DEF", "DEF"],
            "pregame_team_win_prob": [0.50, None],
            "replacement_team_win_prob": [0.47, 0.47],
        }
    )
    report = build_player_impact_report(
        snapshot,
        sport="soccer",
        position="DEF",
        team="BBB",
    )
    assert report.rows[0].eligible_games == 1
    assert report.missing_snapshots == 1


def test_mutating_later_data_does_not_change_earlier_impact() -> None:
    earlier = pl.DataFrame(
        {
            "player_id": ["1"],
            "player_name": ["Alice"],
            "team": ["AAA"],
            "position": ["FWD"],
            "pregame_team_win_prob": [0.60],
            "replacement_team_win_prob": [0.55],
        }
    )
    later = pl.DataFrame(
        {
            "player_id": ["2"],
            "player_name": ["Bob"],
            "team": ["BBB"],
            "position": ["FWD"],
            "pregame_team_win_prob": [0.70],
            "replacement_team_win_prob": [0.60],
            "game_date": ["2025-02-01"],
        }
    )
    baseline = build_player_impact_report(
        earlier.with_columns(pl.lit("2025-01-01").alias("game_date")),
        sport="soccer",
        position="FWD",
    )
    mutated = later.with_columns(pl.lit(0.99).alias("pregame_team_win_prob"))
    changed = build_player_impact_report(
        pl.concat([earlier, mutated], how="diagonal"),
        sport="soccer",
        position="FWD",
    )
    changed_alice = next(row for row in changed.rows if row.player_id == "1")
    assert changed_alice.average_change_pp == baseline.rows[0].average_change_pp
