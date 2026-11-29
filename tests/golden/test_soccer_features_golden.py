"""Golden regression digests for the soccer feature builders (Phase 5 split)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, date, datetime
from typing import Any

import polars as pl
import pytest

from sports_ml.sports.soccer.features.goalkeeper import build_goalkeeper_rolling_features
from sports_ml.sports.soccer.features.player import build_soccer_stage2_player_features
from sports_ml.sports.soccer.features.roster import build_soccer_roster_strength_features
from sports_ml.sports.soccer.features.team import (
    build_soccer_stage1_match_features,
    build_soccer_team_rolling_features,
    compute_cross_competition_fatigue_features,
)
from sports_ml.sports.soccer.ingestion.non_league_fixtures import parse_non_league_fixtures_records
from tests.golden.digest import digest
from tests.sports.soccer.features.test_soccer_features import _synthetic_epl_dataset


def _schedule() -> pl.DataFrame:
    return parse_non_league_fixtures_records(
        [
            {
                "season": 20242025,
                "match_date": "2024-08-21",
                "start_time_utc": "2024-08-21T19:00:00Z",
                "team": "ARS",
                "opponent": "Bayern Munich",
                "competition_type": "UCL",
                "is_home": False,
                "extra_time_played": True,
                "squad_minutes_load": 1320.0,
            },
            {
                "season": 20242025,
                "match_date": "2024-08-14",
                "start_time_utc": "2024-08-14T19:00:00Z",
                "team": "MCI",
                "opponent": "Lazio",
                "competition_type": "EFL_CUP",
                "is_home": True,
                "extra_time_played": False,
            },
        ]
    )


def _team_micro(team_logs: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for i, r in enumerate(team_logs.iter_rows(named=True)):
        if i % 3 == 2:
            continue
        rows.append(
            {
                "match_id": r["match_id"],
                "team": r["team"],
                "open_play_xgf": 0.5 + 0.07 * i,
                "open_play_xga": 0.6 + 0.03 * i,
                "set_piece_xgf": 0.2 + 0.01 * i,
                "set_piece_xga": 0.3,
                "tied_state_npxgd_per_90": 0.1 * (i % 4) - 0.1,
                "box_shot_share": 0.55 + 0.01 * i,
                "throughball_xgf": 0.05 * (i % 3),
            }
        )
    return pl.DataFrame(rows)


def _player_micro(outfield: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for i, r in enumerate(outfield.iter_rows(named=True)):
        if i % 4 == 3:
            continue
        rows.append(
            {
                "match_id": r["match_id"],
                "player_id": r["player_id"],
                "open_play_npxg": 0.1 + 0.02 * (i % 7),
                "set_piece_xg": 0.05 * (i % 3),
            }
        )
    return pl.DataFrame(rows)


def _team_logs_with_cup() -> pl.DataFrame:
    _, team_logs, _, _ = _synthetic_epl_dataset()
    cup = pl.DataFrame(
        [
            {
                "match_id": 999001,
                "match_date": date(2024, 8, 21),
                "start_time_utc": datetime(2024, 8, 21, 19, 0, tzinfo=UTC),
                "season": 20242025,
                "team": "ARS",
                "opponent": "BAY",
                "competition_type": "UCL",
                "is_home": False,
                "goals_for": 2,
                "goals_against": 2,
                "xgf": 1.9,
                "xga": 1.7,
                "npxgf": 1.9,
                "npxga": 1.7,
                "ppda": 8.0,
                "opp_ppda": 12.0,
            }
        ]
    )
    return pl.concat(
        [team_logs.with_columns(pl.lit("EPL").alias("competition_type")), cup],
        how="diagonal_relaxed",
    )


def _matches_with_future() -> pl.DataFrame:
    matches, _, _, _ = _synthetic_epl_dataset()
    fut = pl.DataFrame(
        [
            {
                "sport": "soccer",
                "season": 20242025,
                "matchweek": 3,
                "match_id": 2024004,
                "event_seq": 1,
                "match_date": date(2024, 8, 31),
                "start_time_utc": datetime(2024, 8, 31, 14, 0, tzinfo=UTC),
                "home_team": "MCI",
                "away_team": "IPS",
                "venue_timezone": "Europe/London",
                "game_state": "FUT",
                "home_goals": None,
                "away_goals": None,
                "outcome_1x2": None,
                "home_win": None,
                "is_draw": None,
                "away_win": None,
            }
        ],
        schema=matches.schema,
    )
    return pl.concat([matches, fut])


def _fatigue_target() -> pl.DataFrame:
    rows = []
    for i, (team, opp, is_home) in enumerate(
        [("ARS", "MCI", True), ("MCI", "ARS", False), ("ARS", "LIV", True), ("CHE", "ARS", False)]
    ):
        d = date(2024, 8, 24 + 3 * (i // 2))
        rows.append(
            {
                "season": 20242025,
                "start_time_utc": datetime(d.year, d.month, d.day, 14, 0, tzinfo=UTC),
                "match_date": d,
                "team": team,
                "opponent": opp,
                "is_home": is_home,
            }
        )
    return pl.DataFrame(rows)


def _s1_prediction_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "match_id": [2023001, 2024002, 2024003],
            "home_win_prob": [0.5, 0.3, 0.6],
            "draw_prob": [0.25, 0.3, 0.2],
            "away_win_prob": [0.25, 0.4, 0.2],
            "expected_home_goals": [1.8, 1.1, 2.0],
            "expected_away_goals": [1.0, 1.5, 0.9],
        }
    )


def _squad_meta() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "player_id": [1002, 1003, 1004, 2002],
            "team": ["ARS", "ARS", "ARS", "MCI"],
            "chance_of_playing_next_round": [0, 100, 50, 75],
            "penalties_order": [1, 2, 99, 1],
            "direct_freekicks_order": [2, 1, 99, 3],
            "corners_order": [99, 1, 99, 2],
        }
    )


def _case_team_rolling_basic() -> Any:
    _, team_logs, _, _ = _synthetic_epl_dataset()
    return build_soccer_team_rolling_features(team_logs)


def _case_team_rolling_full() -> Any:
    team_logs = _team_logs_with_cup()
    return build_soccer_team_rolling_features(
        team_logs,
        all_comp_schedule_df=_schedule(),
        team_shot_micro_logs=_team_micro(team_logs.filter(pl.col("competition_type") == "EPL")),
    )


def _case_team_rolling_windows() -> Any:
    _, team_logs, _, _ = _synthetic_epl_dataset()
    return build_soccer_team_rolling_features(
        team_logs, windows=(3, 5), ewma_alpha=0.3, shrinkage_k=4.0
    )


def _case_fatigue_none() -> Any:
    return compute_cross_competition_fatigue_features(_fatigue_target())


def _case_fatigue_schedule() -> Any:
    return compute_cross_competition_fatigue_features(
        _fatigue_target(), _schedule(), max_rest_days=5.0
    )


def _case_fatigue_empty() -> Any:
    return compute_cross_competition_fatigue_features(_fatigue_target().head(0), _schedule())


def _case_stage1_basic() -> Any:
    matches, team_logs, _, _ = _synthetic_epl_dataset()
    return build_soccer_stage1_match_features(matches, team_logs)


def _case_stage1_full() -> Any:
    matches, team_logs, outfield, gk = _synthetic_epl_dataset()
    return build_soccer_stage1_match_features(
        matches,
        team_logs,
        outfield,
        gk,
        all_comp_schedule_df=_schedule(),
        team_shot_micro_logs=_team_micro(team_logs),
    )


def _case_stage1_future_fixture() -> Any:
    _, team_logs, outfield, gk = _synthetic_epl_dataset()
    return build_soccer_stage1_match_features(_matches_with_future(), team_logs, outfield, gk)


def _case_stage1_future_fixture_schedule() -> Any:
    _, team_logs, outfield, _ = _synthetic_epl_dataset()
    return build_soccer_stage1_match_features(
        _matches_with_future(), team_logs, outfield, all_comp_schedule_df=_schedule()
    )


def _case_roster_basic() -> Any:
    _, _, outfield, _ = _synthetic_epl_dataset()
    return build_soccer_roster_strength_features(outfield)


def _case_roster_full() -> Any:
    _, _, outfield, _ = _synthetic_epl_dataset()
    return build_soccer_roster_strength_features(
        outfield,
        all_comp_schedule_df=_schedule(),
        window=5,
        shrinkage_k=5.0,
        excluded_ids_by_match_team={(2024003, "ARS"): [1002], (2024002, "MCI"): [2003, 2004]},
    )


def _case_roster_empty() -> Any:
    _, _, outfield, _ = _synthetic_epl_dataset()
    return build_soccer_roster_strength_features(
        outfield.with_columns(pl.lit("UCL").alias("competition_type"))
    )


def _case_player_basic() -> Any:
    _, team_logs, outfield, gk = _synthetic_epl_dataset()
    return build_soccer_stage2_player_features(
        outfield,
        build_soccer_team_rolling_features(team_logs),
        build_goalkeeper_rolling_features(gk),
    )


def _case_player_full() -> Any:
    _, team_logs, outfield, gk = _synthetic_epl_dataset()
    return build_soccer_stage2_player_features(
        outfield,
        build_soccer_team_rolling_features(team_logs),
        build_goalkeeper_rolling_features(gk),
        player_shot_micro_logs=_player_micro(outfield),
        squad_metadata_df=_squad_meta(),
        stage1_predictions=_s1_prediction_frame(),
        excluded_ids_by_match_team={(2024003, "ARS"): [1002], (2024002, "MCI"): [2003]},
    )


def _case_player_no_team_gk_windows() -> Any:
    _, _, outfield, _ = _synthetic_epl_dataset()
    return build_soccer_stage2_player_features(
        outfield,
        pl.DataFrame(),
        pl.DataFrame(),
        windows=(3, 7),
        ewma_alpha=0.25,
        shrinkage_k=5.0,
    )


CASES: dict[str, Callable[[], Any]] = {
    "team_rolling_basic": _case_team_rolling_basic,
    "team_rolling_full": _case_team_rolling_full,
    "team_rolling_windows": _case_team_rolling_windows,
    "fatigue_none": _case_fatigue_none,
    "fatigue_schedule": _case_fatigue_schedule,
    "fatigue_empty": _case_fatigue_empty,
    "stage1_basic": _case_stage1_basic,
    "stage1_full": _case_stage1_full,
    "stage1_future_fixture": _case_stage1_future_fixture,
    "stage1_future_fixture_schedule": _case_stage1_future_fixture_schedule,
    "roster_basic": _case_roster_basic,
    "roster_full": _case_roster_full,
    "roster_empty": _case_roster_empty,
    "player_basic": _case_player_basic,
    "player_full": _case_player_full,
    "player_no_team_gk_windows": _case_player_no_team_gk_windows,
}

EXPECTED: dict[str, str] = {
    "fatigue_empty": "92f63adf8130f753",
    "fatigue_none": "7698a200a3e9d926",
    "fatigue_schedule": "4b9f36c8d60801f8",
    "player_basic": "1ebfbf16b045b563",
    "player_full": "2db503e8c60a1e5e",
    "player_no_team_gk_windows": "2beeab2f848bd554",
    "roster_basic": "a364ee79ed2b80d8",
    "roster_empty": "202ed4b8a925b0c5",
    "roster_full": "31c2c1c0d348a986",
    "stage1_basic": "875949f1e8613831",
    "stage1_full": "14c640a0d890a42c",
    "stage1_future_fixture": "81286cc0fde901b9",
    "stage1_future_fixture_schedule": "0075225260c61960",
    "team_rolling_basic": "b8b04c72bb67e53d",
    "team_rolling_full": "4e593f01ec809295",
    "team_rolling_windows": "8c79fe307db2a90c",
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_soccer_feature_golden_digest(name: str) -> None:
    assert digest(CASES[name]()) == EXPECTED[name]
