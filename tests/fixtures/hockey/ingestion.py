"""Deterministic NHL API payload builders and raw-lakehouse writer for hockey tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def sample_schedule_payload(game2_state: str = "FUT") -> dict[str, Any]:
    game2: dict[str, Any] = {
        "id": 2024020002,
        "season": 20242025,
        "gameType": 2,
        "startTimeUTC": "2024-10-12T23:00:00Z",
        "gameState": game2_state,
        "homeTeam": {"abbrev": "S.J", "score": 3 if game2_state == "FINAL" else None},
        "awayTeam": {"abbrev": "ARI", "score": 2 if game2_state == "FINAL" else None},
        "gameOutcome": {"lastPeriodType": "SO"} if game2_state == "FINAL" else {},
    }
    return {
        "gameWeek": [
            {
                "date": "2024-10-10",
                "games": [
                    {
                        "id": 2024010001,
                        "season": 20242025,
                        "gameType": 1,  # Preseason -> must be excluded by default
                        "startTimeUTC": "2024-10-05T23:00:00Z",
                        "gameState": "FINAL",
                        "homeTeam": {"abbrev": "BOS", "score": 3},
                        "awayTeam": {"abbrev": "TOR", "score": 1},
                    },
                    {
                        "id": 2024020001,
                        "season": 20242025,
                        "gameType": 2,
                        "startTimeUTC": "2024-10-10T23:00:00Z",
                        "gameState": "FINAL",
                        "homeTeam": {"abbrev": "BOS", "score": 4},
                        "awayTeam": {"abbrev": "TOR", "score": 2},
                        "gameOutcome": {"lastPeriodType": "REG"},
                    },
                ],
            },
            {
                "date": "2024-10-12",
                "games": [game2],
            },
        ]
    }


def sample_boxscore_payload(game_id: int = 2024020001) -> dict[str, Any]:
    return {
        "id": game_id,
        "season": 20242025,
        "gameDate": "2024-10-10",
        "startTimeUTC": "2024-10-10T23:00:00Z",
        "gameState": "FINAL",
        "gameOutcome": {"lastPeriodType": "REG"},
        "homeTeam": {"abbrev": "BOS", "score": 4, "sog": 32},
        "awayTeam": {"abbrev": "TOR", "score": 2, "sog": 28},
        "playerByGameStats": {
            "homeTeam": {
                "forwards": [
                    {
                        "playerId": 8477956,
                        "name": {"default": "David Pastrnak"},
                        "toi": "19:30",
                        "powerPlayToi": "03:30",
                        "shorthandedToi": "00:00",
                        "goals": 2,
                        "assists": 1,
                        "points": 3,
                        "sog": 6,
                        "powerPlayGoals": 1,
                        "blockedShots": 1,
                        "pim": 2,
                    }
                ],
                "defense": [
                    {
                        "playerId": 8479325,
                        "name": {"default": "Charlie McAvoy"},
                        "toi": "24:15",
                        "powerPlayToi": "02:15",
                        "shorthandedToi": "03:00",
                        "goals": 0,
                        "assists": 2,
                        "points": 2,
                        "sog": 3,
                        "powerPlayGoals": 0,
                        "blockedShots": 3,
                        "pim": 0,
                    }
                ],
                "goalies": [
                    {
                        "playerId": 8480280,
                        "name": {"default": "Jeremy Swayman"},
                        "starter": True,
                        "toi": "60:00",
                        "shotsAgainst": 28,
                        "saves": 26,
                        "goalsAgainst": 2,
                    },
                    {
                        "playerId": 8476914,
                        "name": {"default": "Joonas Korpisalo"},
                        "starter": False,
                        "toi": "00:00",
                        "shotsAgainst": 0,
                        "saves": 0,
                        "goalsAgainst": 0,
                    },
                ],
            },
            "awayTeam": {
                "forwards": [
                    {
                        "playerId": 8479318,
                        "name": {"default": "Auston Matthews"},
                        "toi": "21:00",
                        "powerPlayToi": "04:00",
                        "shorthandedToi": "00:30",
                        "goals": 1,
                        "assists": 0,
                        "points": 1,
                        "sog": 5,
                        "powerPlayGoals": 0,
                        "blockedShots": 1,
                        "pim": 0,
                    }
                ],
                "defense": [
                    {
                        "playerId": 8476853,
                        "name": {"default": "Morgan Rielly"},
                        "toi": "23:00",
                        "powerPlayToi": "03:00",
                        "shorthandedToi": "01:30",
                        "goals": 0,
                        "assists": 1,
                        "points": 1,
                        "sog": 2,
                        "powerPlayGoals": 0,
                        "blockedShots": 2,
                        "pim": 0,
                    }
                ],
                "goalies": [
                    {
                        "playerId": 8479361,
                        "name": {"default": "Joseph Woll"},
                        "starter": True,
                        "toi": "58:45",
                        "shotsAgainst": 32,
                        "saves": 28,
                        "goalsAgainst": 4,
                    }
                ],
            },
        },
    }


def populate_raw_fixture_lakehouse(root_dir: Path) -> None:
    """Write deterministic raw NHL API JSONs and MoneyPuck CSVs into `root_dir/data/raw/`."""
    sched_dir = root_dir / "data" / "raw" / "nhl_api" / "schedules"
    box_dir = root_dir / "data" / "raw" / "nhl_api" / "boxscores"
    mp_dir = root_dir / "data" / "raw" / "moneypuck"
    sched_dir.mkdir(parents=True, exist_ok=True)
    box_dir.mkdir(parents=True, exist_ok=True)
    mp_dir.mkdir(parents=True, exist_ok=True)

    game_Week = []
    for idx in range(6):
        gid = 2024020001 + idx
        d_str = f"2024-10-{10 + idx * 2:02d}"
        home_t = "BOS" if idx % 2 == 0 else "TOR"
        away_t = "TOR" if idx % 2 == 0 else "BOS"
        h_score = 4 if idx % 2 == 0 else 2
        a_score = 2 if idx % 2 == 0 else 3
        game_Week.append(
            {
                "date": d_str,
                "games": [
                    {
                        "id": gid,
                        "season": 20242025,
                        "gameType": 2,
                        "startTimeUTC": f"{d_str}T23:00:00Z",
                        "gameState": "FINAL",
                        "homeTeam": {"abbrev": home_t, "score": h_score},
                        "awayTeam": {"abbrev": away_t, "score": a_score},
                        "gameOutcome": {"lastPeriodType": "REG"},
                    }
                ],
            }
        )

        box_payload = {
            "id": gid,
            "season": 20242025,
            "gameDate": d_str,
            "startTimeUTC": f"{d_str}T23:00:00Z",
            "gameState": "FINAL",
            "gameOutcome": {"lastPeriodType": "REG"},
            "homeTeam": {"abbrev": home_t, "score": h_score, "sog": 32},
            "awayTeam": {"abbrev": away_t, "score": a_score, "sog": 27},
            "playerByGameStats": {
                "homeTeam": {
                    "forwards": [
                        {
                            "playerId": 8477956 if home_t == "BOS" else 8479318,
                            "name": {"default": "Star Forward H"},
                            "toi": "20:00",
                            "powerPlayToi": "03:30",
                            "shorthandedToi": "00:00",
                            "goals": 2,
                            "assists": 1,
                            "points": 3,
                            "sog": 5,
                            "powerPlayGoals": 1,
                            "blockedShots": 1,
                            "pim": 0,
                        }
                    ],
                    "defense": [
                        {
                            "playerId": 8479325 if home_t == "BOS" else 8476853,
                            "name": {"default": "Top Defense H"},
                            "toi": "23:30",
                            "powerPlayToi": "02:30",
                            "shorthandedToi": "02:00",
                            "goals": 0,
                            "assists": 1,
                            "points": 1,
                            "sog": 3,
                            "powerPlayGoals": 0,
                            "blockedShots": 2,
                            "pim": 2,
                        }
                    ],
                    "goalies": [
                        {
                            "playerId": 8480280 if home_t == "BOS" else 8479361,
                            "name": {"default": "Starter H"},
                            "starter": True,
                            "toi": "60:00",
                            "shotsAgainst": 27,
                            "saves": 25,
                            "goalsAgainst": a_score,
                        }
                    ],
                },
                "awayTeam": {
                    "forwards": [
                        {
                            "playerId": 8479318 if away_t == "TOR" else 8477956,
                            "name": {"default": "Star Forward A"},
                            "toi": "20:30",
                            "powerPlayToi": "03:30",
                            "shorthandedToi": "00:00",
                            "goals": 1,
                            "assists": 1,
                            "points": 2,
                            "sog": 4,
                            "powerPlayGoals": 0,
                            "blockedShots": 1,
                            "pim": 0,
                        }
                    ],
                    "defense": [
                        {
                            "playerId": 8476853 if away_t == "TOR" else 8479325,
                            "name": {"default": "Top Defense A"},
                            "toi": "23:00",
                            "powerPlayToi": "02:00",
                            "shorthandedToi": "02:00",
                            "goals": 0,
                            "assists": 1,
                            "points": 1,
                            "sog": 2,
                            "powerPlayGoals": 0,
                            "blockedShots": 2,
                            "pim": 0,
                        }
                    ],
                    "goalies": [
                        {
                            "playerId": 8479361 if away_t == "TOR" else 8480280,
                            "name": {"default": "Starter A"},
                            "starter": True,
                            "toi": "60:00",
                            "shotsAgainst": 32,
                            "saves": 28,
                            "goalsAgainst": h_score,
                        }
                    ],
                },
            },
        }
        (box_dir / f"{gid}.json").write_text(json.dumps(box_payload), encoding="utf-8")

    (sched_dir / "schedule_2024-10-10.json").write_text(
        json.dumps({"gameWeek": game_Week}), encoding="utf-8"
    )

    # Also add upcoming FUT club schedule games for COL and BOS
    club_col_games = [
        {
            "id": 2024020010,
            "season": 20242025,
            "gameType": 2,
            "gameDate": "2024-10-22",
            "startTimeUTC": "2024-10-22T23:00:00Z",
            "gameState": "FUT",
            "homeTeam": {"abbrev": "COL"},
            "awayTeam": {"abbrev": "BOS"},
        },
        {
            "id": 2024020011,
            "season": 20242025,
            "gameType": 2,
            "gameDate": "2024-10-24",
            "startTimeUTC": "2024-10-24T23:00:00Z",
            "gameState": "FUT",
            "homeTeam": {"abbrev": "TOR"},
            "awayTeam": {"abbrev": "COL"},
        },
        {
            "id": 2024020012,
            "season": 20242025,
            "gameType": 2,
            "gameDate": "2024-10-26",
            "startTimeUTC": "2024-10-26T23:00:00Z",
            "gameState": "FUT",
            "homeTeam": {"abbrev": "COL"},
            "awayTeam": {"abbrev": "TOR"},
        },
    ]
    (sched_dir / "club_COL_20242025.json").write_text(
        json.dumps({"games": club_col_games}), encoding="utf-8"
    )
