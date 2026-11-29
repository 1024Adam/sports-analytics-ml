"""Golden digests for hockey ingestion parsers/aggregators (Phase 5 split regression guard)."""

from __future__ import annotations

import copy
from datetime import UTC, date, datetime
from typing import Any

from sports_ml.sports.hockey.ingestion.nhl_api import parse_boxscore_payload
from sports_ml.sports.hockey.ingestion.pbp_shots import (
    aggregate_shot_events_to_micro_logs,
    parse_moneypuck_shots_csv,
    parse_nhl_pbp_payload,
)
from tests.golden.digest import digest
from tests.sports.hockey.ingestion.test_ingestion import _sample_boxscore_payload


def _variants() -> dict[str, dict[str, Any]]:
    base = _sample_boxscore_payload()

    shootout_home = copy.deepcopy(base)
    shootout_home["gameOutcome"] = {"lastPeriodType": "SO"}
    shootout_home["homeTeam"]["score"] = 3
    shootout_home["awayTeam"]["score"] = 2

    shootout_away = copy.deepcopy(shootout_home)
    shootout_away["homeTeam"]["score"] = 2
    shootout_away["awayTeam"]["score"] = 4

    no_team_sog = copy.deepcopy(base)
    no_team_sog["homeTeam"]["sog"] = 0
    no_team_sog.pop("startTimeUTC")
    no_team_sog.pop("season")

    pp_fallback = copy.deepcopy(base)
    skater = pp_fallback["playerByGameStats"]["homeTeam"]["forwards"][0]
    skater["powerPlayToi"] = "00:00"
    skater["name"] = "Plain Name"

    goalies = copy.deepcopy(base)
    home_goalies = goalies["playerByGameStats"]["homeTeam"]["goalies"]
    home_goalies[0].pop("starter")
    home_goalies.append(
        {
            "playerId": 8476914,
            "name": {"default": "Backup"},
            "toi": "00:00",
            "shotsAgainst": 0,
            "goalsAgainst": 0,
        }
    )
    home_goalies.append(
        {
            "playerId": 8476915,
            "name": {"default": "Relief"},
            "toi": "12:10",
            "shotsAgainst": 5,
            "goalsAgainst": 1,
            "saves": 4,
        }
    )

    empty = copy.deepcopy(base)
    empty.pop("playerByGameStats")

    return {
        "base": base,
        "shootout_home": shootout_home,
        "shootout_away": shootout_away,
        "no_team_sog": no_team_sog,
        "pp_fallback": pp_fallback,
        "goalies": goalies,
        "empty": empty,
    }


EXPECTED_BOXSCORE = {
    "base": "95c5a27e14ffe1ad",
    "shootout_home": "b2a9c96c0ebcec0c",
    "shootout_away": "2371434b79ce8390",
    "no_team_sog": "a35704a6dd570a53",
    "pp_fallback": "fbb0fdad2ff733d7",
    "goalies": "f389e81b3854ff05",
    "empty": "e1acbfdecad60802",
}


def test_parse_boxscore_payload_golden() -> None:
    actual = {name: digest(parse_boxscore_payload(p)) for name, p in _variants().items()}
    assert actual == EXPECTED_BOXSCORE


def _shot_records() -> list[dict[str, Any]]:
    base: dict[str, Any] = {
        "game_id": 2024020001,
        "season": 20242025,
        "game_date": "2024-10-10",
        "homeTeamCode": "BOS",
        "awayTeamCode": "TOR",
        "isHomeTeam": True,
        "homeTeamGoals": 2,
        "awayTeamGoals": 1,
        "xCordAdjusted": 78.0,
        "yCordAdjusted": 5.0,
        "xGoal": 0.15,
        "shotRush": 1,
        "shotRebound": 0,
        "shooterPlayerId": 8477956,
    }
    return [
        base,
        {
            **base,
            "isHomeTeam": False,
            "xGoal": 0.07,
            "shotRebound": "1",
            "shooterPlayerId": 8479318,
        },
        {**base, "isHomeTeam": "", "team": "TOR", "xGoal": None, "xCord": 60.0, "yCord": -12.0},
        {**base, "xGoal": None, "xCordAdjusted": None, "x": 40.0, "y": 30.0, "shotRush": 0},
        {**base, "xCordAdjusted": "", "yCordAdjusted": "", "xg": "0.3", "xGoal": None},
        {**base, "score_diff": -2, "shotDistance": 0.4, "shooterPlayerId": "bad"},
        {**base, "shooterPlayerId": 0, "shotRebound": True},
        {**base, "shooterPlayerId": None, "playerId": 8473419},
        {**base, "homeSkatersOnIce": 6, "situation": "pp"},
        {**base, "homeSkatersOnIce": 6, "situation": "5v5"},
        {**base, "event": "BLOCKED_SHOT"},
        {**base, "game_id": 20123, "season": "2024", "game_date": date(2024, 10, 12)},
        {**base, "game_id": 345, "start_time_utc": datetime(2024, 10, 15, 22, 0)},
        {
            **base,
            "game_id": 2024020004,
            "start_time_utc": datetime(2024, 10, 16, 20, 0, tzinfo=UTC),
            "homeTeamCode": "S.J",
            "awayTeamCode": "ARI",
            "isHomeTeam": False,
            "homeTeamGoals": 0,
            "awayTeamGoals": 3,
        },
    ]


def _pbp_payload() -> dict[str, Any]:
    def play(
        type_key: str, sec: str, team_id: int, *, code: str = "1551", **extra: Any
    ) -> dict[str, Any]:
        return {
            "typeDescKey": type_key,
            "timeInPeriod": sec,
            "periodDescriptor": {"number": 1},
            "situationCode": code,
            "details": {
                "eventOwnerTeamId": team_id,
                "xCoord": 70.0,
                "yCoord": 8.0,
                "shootingPlayerId": 8477956 + team_id,
                **extra,
            },
        }

    return {
        "id": 2024020010,
        "season": 20242025,
        "startTimeUTC": "2024-10-20T23:00:00Z",
        "homeTeam": {"id": 6, "abbrev": "BOS"},
        "awayTeam": {"id": 10, "abbrev": "TOR"},
        "plays": [
            play("shot-on-goal", "01:00", 6),
            play("goal", "01:02", 6, scoringPlayerId=8477956),
            play("missed-shot", "05:00", 10, shotType="breakaway"),
            play("shot-on-goal", "05:02", 10, xGoal=0.2),
            play("shot-on-goal", "06:00", 6, code="1451"),
            play("faceoff", "07:00", 6),
            play("goal", "10:00", 10),
            play("shot-on-goal", "12:00", 6),
        ],
    }


def test_aggregate_shot_events_golden() -> None:
    assert digest(aggregate_shot_events_to_micro_logs(_shot_records())) == "fe109b3ba112ac42"
    assert digest(aggregate_shot_events_to_micro_logs([])) == "7a1d9f215cdb82e2"


def test_parse_pbp_payload_and_csv_golden() -> None:
    assert digest(parse_nhl_pbp_payload(_pbp_payload())) == "9a6b40c4991c51bf"
    csv_text = (
        "game_id,season,game_date,homeTeamCode,awayTeamCode,isHomeTeam,homeTeamGoals,"
        "awayTeamGoals,xCordAdjusted,yCordAdjusted,xGoal,shotRush,shotRebound,shooterPlayerId\n"
        "2024020001,2024,2024-10-10,BOS,TOR,1,1,0,80,3,0.12,1,0,8477956\n"
        "2024020001,2024,2024-10-10,BOS,TOR,0,1,0,60,-9,0.05,0,1,8479318\n"
    )
    assert digest(parse_moneypuck_shots_csv(csv_text)) == "e93ad26135de18f5"
