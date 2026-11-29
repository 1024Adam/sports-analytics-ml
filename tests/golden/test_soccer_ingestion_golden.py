"""Golden regression digests for the soccer ingestion parsers/reconciler (Phase 5 split)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from sports_ml.sports.soccer.ingestion.football_data import parse_football_data_csv
from sports_ml.sports.soccer.ingestion.non_league_fixtures import parse_non_league_fixtures_records
from sports_ml.sports.soccer.ingestion.reconciler import SoccerSilverReconciler
from sports_ml.sports.soccer.ingestion.shot_events import parse_understat_match_shots_payload
from sports_ml.sports.soccer.ingestion.understat import parse_understat_team_matches_payload
from tests.golden.digest import digest


def _shot(
    sid: int,
    minute: int,
    side: str,
    situation: str,
    xg: float,
    x: float,
    y: float,
    result: str,
    pid: int,
    player: str,
    *,
    match_id: int = 101,
    last_action: str = "Standard",
    **extra: Any,
) -> dict[str, Any]:
    return {
        "id": sid,
        "match_id": match_id,
        "season": 2024,
        "date": "2024-08-17",
        "minute": minute,
        "h_team": "Arsenal",
        "a_team": "Wolves",
        "h_a": side,
        "situation": situation,
        "lastAction": last_action,
        "X": x,
        "Y": y,
        "xG": xg,
        "result": result,
        "player_id": pid,
        "player": player,
        **extra,
    }


def _shots_hq() -> dict[str, Any]:
    return {
        "h": [
            _shot(
                1,
                12,
                "h",
                "OpenPlay",
                0.34,
                0.88,
                0.48,
                "Goal",
                1001,
                "Saka",
                last_action="Throughball",
            ),
            _shot(2, 38, "h", "FromCorner", 0.28, 0.95, 0.50, "SavedShot", 1002, "Gabriel"),
            _shot(3, 75, "h", "Penalty", 0.76, 0.885, 0.50, "Goal", 1001, "Saka"),
            _shot(9, 80, "h", "OpenPlay", 0.05, 0.70, 0.10, "OwnGoal", 1003, "Rice"),
        ],
        "a": [
            _shot(4, 55, "a", "DirectFreekick", 0.07, 0.76, 0.52, "MissedShots", 2001, "Cunha"),
            _shot(5, 84, "a", "OpenPlay", 0.04, 0.78, 0.30, "BlockedShot", 2001, "Cunha"),
            _shot(6, 60, "a", "SetPiece", 0.11, 99.0, 50.0, "Goal", 0, "", last_action="Chipped"),
        ],
    }


def _shots_flat_two_matches() -> list[dict[str, Any]]:
    rows = [
        _shot(1, 5, "h", "OpenPlay", 0.2, 0.9, 0.5, "Goal", 11, "A One", match_id=201),
        _shot(2, 20, "a", "OpenPlay", 0.3, 0.8, 0.4, "Goal", 21, "B One", match_id=201),
        _shot(3, 70, "a", "FromCorner", 0.4, 0.95, 0.5, "Goal", 21, "B One", match_id=201),
        _shot(4, 15, "h", "Penalty", 0.76, 0.88, 0.5, "SavedShot", 12, "A Two", match_id=202),
    ]
    rows.append({**rows[0], "id": 7, "match_id": 202, "season": "20242025", "score_diff": 3})
    rows.append(
        {
            "id": 8,
            "match_id": 202,
            "minute": "",
            "home_team": "MCI",
            "away_team": "LIV",
            "team": "LIV",
            "situation": None,
            "xg": None,
            "x": None,
            "y": None,
            "player_name": "No Id",
            "start_time_utc": datetime(2024, 9, 1, 12, 0, tzinfo=UTC),
        }
    )
    rows.append(
        {
            "id": 9,
            "match_id": 203,
            "date": date(2024, 9, 2),
            "h_team": "Chelsea",
            "a_team": "Spurs",
            "team": "Spurs",
            "xG": 0.5,
            "player_id": "77",
            "result": "own_goal",
        }
    )
    rows.append({"id": 10, "match_id": 203, "start_time_utc": datetime(2024, 9, 2, 14, 0)})
    return rows


def _case_shots_hq() -> Any:
    return parse_understat_match_shots_payload(_shots_hq())


def _case_shots_flat() -> Any:
    return parse_understat_match_shots_payload(_shots_flat_two_matches(), default_season=20232024)


def _case_shots_shots_key() -> Any:
    return parse_understat_match_shots_payload({"shots": _shots_flat_two_matches()[:4]})


def _case_shots_empty() -> Any:
    return parse_understat_match_shots_payload({"h": [], "a": []})


_FD_CSV = (
    "\ufeffDiv,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR,HS,AS,HST,AST,HF,AF,HC,AC,HY,AY,HR,AR,"
    "PSCH,PSCD,PSCA,B365H,B365D,B365A,AvgH,AvgD,AvgA\n"
    "E0,17/08/2024,15:00,Arsenal,Man City,2,1,H,15,11,6,4,10,12,7,4,2,3,0,0,"
    "2.1,3.4,3.6,2.0,3.3,3.5,,,\n"
    "E0,24/08/24,,Man City,Arsenal,2,2,D,18,9,7,3,9,14,8,2,1,4,0,1,"
    ",,,1.9,3.5,4.2,,,\n"
    "E0,2024-08-31,17:30:00,Liverpool,Chelsea,0,3,A,,,,,,,,,,,,,,,,,,,2.2,3.2,3.4\n"
    "E0,07/09/2024,12:30,Spurs,Newcastle,,,,,,,,,,,,,,,,,,,,,,,,\n"
    "E0,not-a-date,12:30,Spurs,Newcastle,1,0,H,,,,,,,,,,,,,,,,,,,,\n"
    "E0,14/09/2024,16:00,,Newcastle,1,0,H,,,,,,,,,,,,,,,,,,,,\n"
)


def _case_football_data_full() -> Any:
    return parse_football_data_csv(_FD_CSV, season=20242025)


def _case_football_data_empty() -> Any:
    return parse_football_data_csv("Div,Date,HomeTeam,AwayTeam\n", season=20242025)


def _us_team_payload() -> dict[str, Any]:
    return {
        "88": {
            "title": "Arsenal",
            "history": [
                {
                    "h_a": "h",
                    "xG": 1.85,
                    "xGA": 1.10,
                    "npxG": 1.5,
                    "npxGA": 0.0,
                    "ppda": {"att": 210, "def": 24},
                    "ppda_allowed": {"att": 260, "def": 0},
                    "deep": 9,
                    "deep_allowed": 5,
                    "date": "2024-08-17 14:00:00",
                },
                {"h_a": "a", "xG": 0.5, "ppda": 9.5, "ppda_allowed": 0, "date": "2024-08-24"},
                {"h_a": "a", "xG": 9.9},
            ],
        },
        "bad": "skip-me",
        "89": {
            "title": "Manchester City",
            "history": [
                {
                    "h_a": "a",
                    "xG": 1.10,
                    "xGA": 1.85,
                    "ppda": {"att": 260, "def": 20},
                    "deep": 5,
                    "date": "2024-08-17 14:00:00",
                }
            ],
        },
    }


def _us_team_list() -> list[dict[str, Any]]:
    return [
        {
            "datetime": "2024-08-17 14:00:00",
            "h": {"title": "Arsenal"},
            "a": {"short_title": "MCI"},
            "xG": {"h": "1.2", "a": "0.8"},
            "npxG": {"h": 1.0, "a": None},
            "home_ppda": 9.0,
            "away_ppda": 12.5,
            "home_deep": 8,
            "away_deep": 4,
        },
        {
            "date": "2024-08-24",
            "h": "x",
            "a": "y",
            "home_team": "Chelsea",
            "away_team": "Liverpool",
            "home_xg": 2.0,
            "away_xg": 1.0,
            "home_npxg": 1.8,
            "away_npxg": 0.9,
        },
        {"h": {"title": "Nope"}},
    ]


def _case_us_teams_mapping() -> Any:
    return parse_understat_team_matches_payload(_us_team_payload(), season=20242025)


def _case_us_teams_list() -> Any:
    return parse_understat_team_matches_payload(_us_team_list(), season=20242025)


def _case_us_teams_empty() -> Any:
    return parse_understat_team_matches_payload([], season=20242025)


def _non_league_records() -> list[dict[str, Any]]:
    return [
        {
            "season": 20242025,
            "match_date": "2024-10-23",
            "time": "20:00",
            "team": "Arsenal",
            "opponent": "Bayern Munich",
            "competition_type": "Champions League",
            "is_home": "false",
            "extra_time_played": "aet",
            "squad_minutes_load": "1250",
        },
        {
            "kickoff_time": "2024-11-05T19:45:00Z",
            "team": "Liverpool",
            "opponent": "Brighton",
            "competition": "EFL Cup",
            "is_home": True,
            "venue_lat": "53.43",
            "venue_lon": "-2.96",
        },
        {
            "date": "30/10/2024",
            "home_team": "Arsenal",
            "away_team": "Villarreal",
            "competition_type": "UEL",
            "extra_time_played": True,
            "squad_minutes_load": 1100,
            "venue_lat": 51.55,
            "venue_lon": -0.1,
        },
        {
            "datetime": datetime(2025, 1, 14, 19, 45, tzinfo=UTC),
            "home_team": "Real Madrid",
            "away_team": "Chelsea",
            "competition_type": "UCL",
        },
        {
            "date": "2025-02-01",
            "home_team": "Spurs",
            "away_team": "Wolves",
            "competition_type": "UNKNOWN",
        },
        {"team": "Arsenal", "opponent": "X"},
        {"match_date": "2024-12-01", "competition_type": "FA_CUP"},
    ]


def _case_non_league_records() -> Any:
    return parse_non_league_fixtures_records(_non_league_records())


def _case_non_league_default_season() -> Any:
    return parse_non_league_fixtures_records(_non_league_records()[1:3], default_season=20232024)


def _case_non_league_empty() -> Any:
    return parse_non_league_fixtures_records([{"team": "Arsenal"}])


def _fd_frames() -> tuple[pl.DataFrame, pl.DataFrame]:
    matches, box = parse_football_data_csv(_FD_CSV, season=20242025)
    return matches, box


def _us_frame() -> pl.DataFrame:
    return parse_understat_team_matches_payload(_us_team_payload(), season=20242025)


def _case_reconcile_team_logs_bare(tmp_path: Path) -> Any:
    matches, _ = _fd_frames()
    rec = SoccerSilverReconciler(silver_dir=tmp_path / "a")
    return rec.reconcile_team_match_logs(matches, persist=False)


def _case_reconcile_team_logs_full(tmp_path: Path) -> Any:
    matches, box = _fd_frames()
    rec = SoccerSilverReconciler(silver_dir=tmp_path / "b")
    return rec.reconcile_team_match_logs(
        matches, football_data_box_df=box, understat_teams_df=_us_frame(), persist=False
    )


def _case_reconcile_team_logs_box_only(tmp_path: Path) -> Any:
    matches, box = _fd_frames()
    rec = SoccerSilverReconciler(silver_dir=tmp_path / "c")
    return rec.reconcile_team_match_logs(matches, football_data_box_df=box, persist=False)


def _case_reconcile_team_logs_upsert(tmp_path: Path) -> Any:
    matches, box = _fd_frames()
    rec = SoccerSilverReconciler(silver_dir=tmp_path / "d")
    rec.reconcile_team_match_logs(matches.head(1), football_data_box_df=box)
    merged = rec.reconcile_team_match_logs(
        matches, football_data_box_df=box, understat_teams_df=_us_frame()
    )
    empty_after = rec.reconcile_team_match_logs(matches.filter(pl.col("game_state") == "FUT"))
    return merged, empty_after


def _case_reconcile_team_logs_no_final(tmp_path: Path) -> Any:
    matches, _ = _fd_frames()
    rec = SoccerSilverReconciler(silver_dir=tmp_path / "e")
    return rec.reconcile_team_match_logs(matches.filter(pl.col("game_state") == "FUT"))


CASES: dict[str, Callable[[Path], Any]] = {
    "shots_hq": lambda _p: _case_shots_hq(),
    "shots_flat": lambda _p: _case_shots_flat(),
    "shots_shots_key": lambda _p: _case_shots_shots_key(),
    "shots_empty": lambda _p: _case_shots_empty(),
    "football_data_full": lambda _p: _case_football_data_full(),
    "football_data_empty": lambda _p: _case_football_data_empty(),
    "us_teams_mapping": lambda _p: _case_us_teams_mapping(),
    "us_teams_list": lambda _p: _case_us_teams_list(),
    "us_teams_empty": lambda _p: _case_us_teams_empty(),
    "non_league_records": lambda _p: _case_non_league_records(),
    "non_league_default_season": lambda _p: _case_non_league_default_season(),
    "non_league_empty": lambda _p: _case_non_league_empty(),
    "reconcile_team_logs_bare": _case_reconcile_team_logs_bare,
    "reconcile_team_logs_full": _case_reconcile_team_logs_full,
    "reconcile_team_logs_box_only": _case_reconcile_team_logs_box_only,
    "reconcile_team_logs_upsert": _case_reconcile_team_logs_upsert,
    "reconcile_team_logs_no_final": _case_reconcile_team_logs_no_final,
}

EXPECTED: dict[str, str] = {
    "football_data_empty": "63d12e83ae087796",
    "football_data_full": "fb8c520575d2108e",
    "non_league_default_season": "73575b916c911aa0",
    "non_league_empty": "4386590873e923a7",
    "non_league_records": "2dc437165bcfbe56",
    "reconcile_team_logs_bare": "ee43ddc40de08b8a",
    "reconcile_team_logs_box_only": "60161dc0d87e4248",
    "reconcile_team_logs_full": "86252caa936030c5",
    "reconcile_team_logs_no_final": "4ad77ea77815296c",
    "reconcile_team_logs_upsert": "cb14cb3ba2fb4a58",
    "shots_empty": "b6dfb64ca364ead2",
    "shots_flat": "75f2673ce6b4aa82",
    "shots_hq": "c4c0382b7381f70b",
    "shots_shots_key": "9cdde5cd13c40957",
    "us_teams_empty": "ed0a2098db77f377",
    "us_teams_list": "1d8c57beb29c4e11",
    "us_teams_mapping": "8a0b501bb4c03fe8",
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_soccer_ingestion_golden_digest(name: str, tmp_path: Path) -> None:
    assert digest(CASES[name](tmp_path)) == EXPECTED[name]
