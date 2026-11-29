"""Deterministic offline MLB/NPB raw-cache payloads shared across tests."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

from sports_ml.core.data.cache import write_cached_json


def sample_mlb_boxscore_payload() -> dict[str, Any]:
    def _make_side(
        abbrev: str,
        runs: int,
        sp_id: int,
        rp_id: int,
        batter_base_id: int,
    ) -> dict[str, Any]:
        players: dict[str, Any] = {
            f"ID{sp_id}": {
                "person": {"id": sp_id, "fullName": f"Starter {sp_id}"},
                "pitchHand": {"code": "R"},
                "stats": {
                    "pitching": {
                        "inningsPitched": "6.1",
                        "battersFaced": 24,
                        "numberOfPitches": 96,
                        "strikes": 64,
                        "hits": 4,
                        "runs": 2,
                        "earnedRuns": 2,
                        "homeRuns": 1,
                        "baseOnBalls": 1,
                        "intentionalWalks": 0,
                        "hitByPitch": 0,
                        "strikeOuts": 8,
                        "groundOuts": 6,
                        "airOuts": 5,
                        "lineOuts": 0,
                    }
                },
            },
            f"ID{rp_id}": {
                "person": {"id": rp_id, "fullName": f"Reliever {rp_id}"},
                "pitchHand": {"code": "L"},
                "stats": {
                    "pitching": {
                        "inningsPitched": "2.2",
                        "battersFaced": 9,
                        "numberOfPitches": 35,
                        "strikes": 24,
                        "hits": 1,
                        "runs": 0,
                        "earnedRuns": 0,
                        "homeRuns": 0,
                        "baseOnBalls": 1,
                        "intentionalWalks": 0,
                        "hitByPitch": 0,
                        "strikeOuts": 3,
                        "groundOuts": 3,
                        "airOuts": 2,
                        "lineOuts": 0,
                    }
                },
            },
        }
        batter_ids: list[int] = []
        for slot in range(1, 10):
            bid = batter_base_id + slot
            batter_ids.append(bid)
            players[f"ID{bid}"] = {
                "person": {"id": bid, "fullName": f"Batter {bid}"},
                "batSide": {"code": "L" if slot % 2 == 0 else "R"},
                "position": {"abbreviation": "C" if slot == 9 else "OF"},
                "battingOrder": f"{slot}00",
                "stats": {
                    "batting": {
                        "plateAppearances": 4,
                        "atBats": 3,
                        "hits": 1 if slot <= 5 else 0,
                        "doubles": 1 if slot == 2 else 0,
                        "triples": 0,
                        "homeRuns": 1 if slot == 4 else 0,
                        "runs": 1 if slot <= runs else 0,
                        "rbi": 1 if slot <= runs else 0,
                        "baseOnBalls": 1,
                        "intentionalWalks": 0,
                        "hitByPitch": 0,
                        "strikeOuts": 1,
                        "sacFlies": 0,
                        "stolenBases": 1 if slot == 1 else 0,
                        "caughtStealing": 0,
                    }
                },
            }
        # Add 1 pinch hitter (slot 0, battingOrder '901')
        ph_id = batter_base_id + 99
        batter_ids.append(ph_id)
        players[f"ID{ph_id}"] = {
            "person": {"id": ph_id, "fullName": f"Pinch {ph_id}"},
            "batSide": {"code": "S"},
            "position": {"abbreviation": "PH"},
            "battingOrder": "901",
            "stats": {
                "batting": {
                    "plateAppearances": 1,
                    "atBats": 1,
                    "hits": 0,
                    "doubles": 0,
                    "triples": 0,
                    "homeRuns": 0,
                    "runs": 0,
                    "rbi": 0,
                    "baseOnBalls": 0,
                    "intentionalWalks": 0,
                    "hitByPitch": 0,
                    "strikeOuts": 1,
                    "sacFlies": 0,
                    "stolenBases": 0,
                    "caughtStealing": 0,
                }
            },
        }
        return {
            "team": {"abbreviation": abbrev},
            "pitchers": [sp_id, rp_id],
            "batters": batter_ids,
            "players": players,
            "teamStats": {
                "batting": {
                    "runs": runs,
                    "hits": 5,
                    "doubles": 1,
                    "triples": 0,
                    "homeRuns": 1,
                    "baseOnBalls": 9,
                    "intentionalWalks": 0,
                    "hitByPitch": 0,
                    "strikeOuts": 10,
                    "sacFlies": 0,
                    "atBats": 28,
                    "plateAppearances": 37,
                    "leftOnBase": 6,
                },
                "pitching": {"inningsPitched": "9.0", "outs": 27},
                "fielding": {"errors": 0},
            },
        }

    return {
        "teams": {
            "home": _make_side("LAD", 5, 801, 811, 1000),
            "away": _make_side("SD", 2, 802, 812, 2000),
        }
    }


def seed_offline_baseball_raw_cache(raw_dir: Path) -> None:
    """Seed deterministic MLB and NPB raw `.json.gz` schedules & boxscores for E2E CLI tests."""
    mlb_sched_dir = raw_dir / "baseball" / "mlb_api" / "schedules"
    mlb_box_dir = raw_dir / "baseball" / "mlb_api" / "boxscores"
    npb_sched_dir = raw_dir / "baseball" / "npb" / "schedules"
    npb_box_dir = raw_dir / "baseball" / "npb" / "boxscores"

    mlb_dates: list[dict[str, Any]] = []
    npb_games: list[dict[str, Any]] = []
    start_d = date(2025, 5, 1)

    for i in range(14):
        d = start_d + timedelta(days=i)
        d_str = d.isoformat()
        gid_mlb = 780000 + i
        is_final = i < 12

        mlb_dates.append(
            {
                "date": d_str,
                "games": [
                    {
                        "gamePk": gid_mlb,
                        "gameNumber": 1,
                        "gameType": "R",
                        "season": "2025",
                        "officialDate": d_str,
                        "gameDate": f"{d_str}T20:10:00Z",
                        "scheduledInnings": 9,
                        "status": {"abstractGameState": "Final" if is_final else "Preview"},
                        "linescore": {"currentInning": 9},
                        "venue": {"name": "Dodger Stadium"},
                        "teams": {
                            "home": {
                                "team": {"abbreviation": "LAD"},
                                "score": 5 if (i % 2 == 0) else 2,
                                "probablePitcher": {"id": 801, "pitchHand": {"code": "R"}},
                            },
                            "away": {
                                "team": {"abbreviation": "SDP"},
                                "score": 2 if (i % 2 == 0) else 5,
                                "probablePitcher": {"id": 802, "pitchHand": {"code": "L"}},
                            },
                        },
                    }
                ],
            }
        )
        if is_final:
            write_cached_json(mlb_box_dir / f"{gid_mlb}.json.gz", sample_mlb_boxscore_payload())

        gid_npb = 9_000_100_000 + i
        h_runs = 2 if i % 5 == 0 else (4 if i % 2 == 0 else 1)
        a_runs = 2 if i % 5 == 0 else (1 if i % 2 == 0 else 4)
        npb_games.append(
            {
                "game_id": gid_npb,
                "game_date": d_str,
                "start_time_utc": f"{d_str}T09:00:00Z",
                "home_team": "HAN",
                "away_team": "YOM",
                "venue": "NPB_KOSHIEN",
                "game_state": "FINAL" if is_final else "FUT",
                "innings_played": 12 if h_runs == a_runs else 9,
                "home_runs": h_runs if is_final else None,
                "away_runs": a_runs if is_final else None,
                "home_sp_id": 9001,
                "away_sp_id": 9002,
                "home_sp_hand": "R",
                "away_sp_hand": "R",
            }
        )
        if is_final:
            write_cached_json(
                npb_box_dir / f"{gid_npb}.json.gz",
                {
                    "home_team": "HAN",
                    "away_team": "YOM",
                    "home": {
                        "runs": h_runs,
                        "pitchers": [
                            {
                                "player_id": 9001,
                                "player_name": "Hiroto Saiki",
                                "pitch_hand": "R",
                                "ip": "7.0",
                                "batters_faced": 26,
                                "pitches_thrown": 100,
                                "hits_allowed": 5,
                                "runs_allowed": a_runs,
                                "er_allowed": a_runs,
                                "bb_allowed": 2,
                                "k_recorded": 8,
                            }
                        ],
                        "batters": [
                            {
                                "player_id": 9100 + s,
                                "player_name": f"Tigers {s}",
                                "bat_side": "L" if s <= 5 else "R",
                                "batting_order_slot": s,
                                "position_group": "OF",
                                "pa": 4,
                                "ab": 3,
                                "hits": 1,
                                "hr": 1 if s == 4 else 0,
                                "runs": 1 if s <= h_runs else 0,
                                "rbi": 1 if s <= h_runs else 0,
                                "bb": 1,
                                "k": 1,
                            }
                            for s in range(1, 10)
                        ],
                    },
                    "away": {
                        "runs": a_runs,
                        "pitchers": [
                            {
                                "player_id": 9002,
                                "player_name": "Shosei Togo",
                                "pitch_hand": "R",
                                "ip": "7.0",
                                "batters_faced": 26,
                                "pitches_thrown": 102,
                                "hits_allowed": 6,
                                "runs_allowed": h_runs,
                                "er_allowed": h_runs,
                                "bb_allowed": 2,
                                "k_recorded": 7,
                            }
                        ],
                        "batters": [
                            {
                                "player_id": 9200 + s,
                                "player_name": f"Giants {s}",
                                "bat_side": "R",
                                "batting_order_slot": s,
                                "position_group": "INF",
                                "pa": 4,
                                "ab": 3,
                                "hits": 1,
                                "hr": 0,
                                "runs": 1 if s <= a_runs else 0,
                                "rbi": 1 if s <= a_runs else 0,
                                "bb": 1,
                                "k": 1,
                            }
                            for s in range(1, 10)
                        ],
                    },
                },
            )

    write_cached_json(
        mlb_sched_dir / "schedule_2025-05-01_2025-05-14.json.gz", {"dates": mlb_dates}
    )
    write_cached_json(npb_sched_dir / "npb_schedule_2025.json.gz", {"games": npb_games})
