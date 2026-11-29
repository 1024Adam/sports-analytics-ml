"""Golden digests for the baseball ingestion parsers (recorded before the Phase 5 split)."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any

import polars as pl

from sports_ml.sports.baseball.ingestion import (
    aggregate_statcast_pitches_to_micro_logs,
    build_npb_team_logs_from_games,
    parse_mlb_boxscore_payload,
    parse_mlb_roster_payload,
    parse_mlb_schedule_payload,
    parse_mlb_schedule_team_logs,
    parse_npb_boxscore_payload,
    parse_npb_calendar_html,
    parse_npb_roster_payload,
    parse_npb_schedule_payload,
)
from tests.golden.digest import digest

EXPECTED: dict[str, str] = {
    "mlb_schedule": "161e960a007a665c",
    "mlb_schedule_empty": "39a37e024591025b",
    "mlb_schedule_team_logs": "95ed304f0464177b",
    "mlb_schedule_team_logs_empty": "990f15ad4eddb16b",
    "mlb_boxscore": "f9e82fb65eb37d94",
    "mlb_boxscore_variant": "b9092da9e91122b6",
    "mlb_boxscore_empty": "345908a29f7cd609",
    "mlb_roster": "8f3da8eac56074a9",
    "npb_schedule": "c1f367aab219f891",
    "npb_schedule_list": "bf4011ccc4e21b06",
    "npb_boxscore": "33af9f0d2a3d86e7",
    "npb_boxscore_variant": "564acf981fe5eec8",
    "npb_roster": "a235af557e0d4198",
    "npb_calendar": "dc50a746bbf69038",
    "npb_team_logs": "3208220d4e0a9bc7",
    "statcast_micro": "aac00364a35698e4",
    "statcast_micro_empty": "209337ca27ff4e4c",
}

_BOX_KW: dict[str, Any] = {
    "game_id": 777001,
    "event_seq": 1,
    "game_date": date(2025, 5, 10),
    "start_time_utc": datetime(2025, 5, 10, 17, 10, tzinfo=UTC),
    "season": 2025,
}


def _mlb_schedule() -> dict[str, Any]:
    final_game: dict[str, Any] = {
        "gamePk": 777001,
        "gameNumber": 1,
        "gameType": "R",
        "season": "2025",
        "officialDate": "2025-05-10",
        "gameDate": "2025-05-10T17:10:00Z",
        "scheduledInnings": 9,
        "status": {"abstractGameState": "Final"},
        "linescore": {
            "currentInning": 10,
            "teams": {
                "home": {"hits": 9, "errors": 1, "leftOnBase": 7},
                "away": {"hits": 4, "errors": 0},
            },
        },
        "venue": {"name": "Dodger Stadium"},
        "teams": {
            "home": {
                "team": {"abbreviation": "LAD", "name": "Los Angeles Dodgers"},
                "score": 5,
                "probablePitcher": {"id": 801, "pitchHand": {"code": "R"}},
            },
            "away": {
                "team": {"abbreviation": "SD", "name": "San Diego Padres"},
                "score": 2,
                "probablePitcher": {"id": 802, "pitchHand": {"code": "L"}},
            },
        },
    }
    preview_game: dict[str, Any] = {
        "gamePk": 777001,
        "gameNumber": 2,
        "gameType": "R",
        "season": "2025",
        "officialDate": "2025-05-10",
        "gameDate": "2025-05-10T23:10:00Z",
        "scheduledInnings": 9,
        "status": {"abstractGameState": "Preview"},
        "venue": {"name": "Dodger Stadium"},
        "teams": {
            "home": {
                "team": {"abbreviation": "LAD"},
                "probablePitcher": {"id": 803, "pitchHand": {"code": "L"}},
            },
            "away": {
                "team": {"abbreviation": "SD"},
                "probablePitcher": {"id": 804, "pitchHand": {"code": "R"}},
            },
        },
    }
    spring_game = {**final_game, "gamePk": 777002, "gameType": "S"}
    no_pk_game = {k: v for k, v in final_game.items() if k != "gamePk"}
    tokyo_tie: dict[str, Any] = {
        "gamePk": 777010,
        "gameNumber": 3,
        "gameType": "F",
        "officialDate": "2025-05-11",
        "scheduledInnings": 9,
        "status": {"codedGameState": "F"},
        "venue": {"name": "Tokyo Dome"},
        "isNeutralSite": True,
        "teams": {
            "home": {
                "team": {"name": "New York Yankees"},
                "score": 3,
                "probablePitcher": {"id": 811, "pitchHand": "L"},
            },
            "away": {
                "team": {"name": "Boston Red Sox"},
                "score": 3,
                "probablePitcher": {"fullName": "No Id"},
            },
        },
    }
    london_loss: dict[str, Any] = {
        "gamePk": 777011,
        "gameType": "L",
        "officialDate": "2025-05-11",
        "game_state": "Final",
        "venue": {"name": "London Stadium"},
        "teams": {
            "home": {"team": {"abbreviation": "NYM"}, "score": 1},
            "away": {"team": {"abbreviation": "PHI"}, "score": 6},
        },
    }
    seoul_game: dict[str, Any] = {
        "gamePk": 777012,
        "gameType": "R",
        "gameDate": "2025-05-12T10:00:00Z",
        "venue": {"name": "Gocheok Sky Dome"},
        "status": {"abstractGameState": "Live"},
        "teams": {
            "home": {"team": {"abbreviation": "LAD"}},
            "away": {"team": {"abbreviation": "SD"}},
        },
    }
    return {
        "dates": [
            {
                "date": "2025-05-10",
                "games": [final_game, preview_game, spring_game, no_pk_game, "junk"],
            },
            {"date": "2025-05-11", "games": [tokyo_tie, london_loss]},
            {"date": "2025-05-12", "games": [seoul_game]},
            "not-a-mapping",
        ]
    }


def _mlb_side(
    abbrev: str, runs: int, sp_id: int, rp_id: int, base: int, *, variant: bool
) -> dict[str, Any]:
    def pitching(ip: str, bf: int, pit: int, er: int) -> dict[str, Any]:
        return {
            "inningsPitched": ip,
            "battersFaced": bf,
            "numberOfPitches": pit,
            "strikes": pit * 2 // 3,
            "hits": 4,
            "runs": er,
            "earnedRuns": er,
            "homeRuns": 1,
            "baseOnBalls": 1,
            "intentionalWalks": 0,
            "hitByPitch": 0,
            "strikeOuts": 8,
            "groundOuts": 6,
            "airOuts": 5,
            "lineOuts": 1,
        }

    def key(pid: int) -> str:
        return str(pid) if variant else f"ID{pid}"

    sp_stats = pitching("6.1", 24, 96, 2)
    rp_stats = pitching("2.2", 9, 35, 1)
    if variant:
        rp_stats["outs"] = 5
        rp_stats["flyOuts"] = 2
        del rp_stats["airOuts"]
    players: dict[str, Any] = {
        key(sp_id): {
            "person": {"id": sp_id, "fullName": f"Starter {sp_id}"},
            "pitchHand": {"code": "R"},
            "stats": {"pitching": sp_stats},
        },
        key(rp_id): {
            "person": {"id": rp_id, "fullName": f"Reliever {rp_id}", "pitchHand": "L"},
            "stats": {"pitching": rp_stats},
        },
    }
    batter_ids: list[int] = []
    for slot in range(1, 10):
        bid = base + slot
        batter_ids.append(bid)
        players[key(bid)] = {
            "person": {"id": bid, "fullName": f"Batter {bid}"},
            "batSide": {"code": "L" if slot % 2 == 0 else "R"},
            "position": {"abbreviation": ["C", "1B", "SS", "LF", "CF", "DH"][slot % 6]},
            "battingOrder": f"{slot}00",
            "stats": {
                "batting": {
                    "plateAppearances": 4 if not variant or slot % 2 else 0,
                    "atBats": 3,
                    "hits": 1 if slot <= 5 else 0,
                    "doubles": 1 if slot == 2 else 0,
                    "triples": 1 if slot == 3 else 0,
                    "homeRuns": 1 if slot == 4 else 0,
                    "runs": 1 if slot <= runs else 0,
                    "rbi": 1 if slot <= runs else 0,
                    "baseOnBalls": 1,
                    "intentionalWalks": 1 if slot == 5 else 0,
                    "hitByPitch": 1 if slot == 6 else 0,
                    "strikeOuts": 1,
                    "sacFlies": 1 if slot == 7 else 0,
                    "stolenBases": 1 if slot == 1 else 0,
                    "caughtStealing": 1 if slot == 8 else 0,
                }
            },
        }
    # Pinch hitter / substitution / empty-bench / zero-PA branches.
    for off, order, stats in (
        (99, "901", {"plateAppearances": 1, "atBats": 1, "strikeOuts": 1}),
        (98, "401", {"plateAppearances": 0}),
        (97, None, {}),
        (96, "5", {"atBats": 2, "hits": 2, "totalBases": 7}),
        (95, "abc", {"atBats": 1}),
    ):
        pid = base + off
        batter_ids.append(pid)
        node: dict[str, Any] = {
            "person": {"id": pid, "fullName": f"Bench {pid}"},
            "batSide": {"code": "S"},
            "position": {"abbreviation": "PH"},
            "stats": {"batting": stats},
        }
        if order is not None:
            node["battingOrder"] = order
        players[key(pid)] = node
    team_stats: dict[str, Any] = {
        "batting": {
            "runs": runs,
            "hits": 5,
            "doubles": 1,
            "triples": 0,
            "homeRuns": 1,
            "baseOnBalls": 9,
            "intentionalWalks": 1,
            "hitByPitch": 1,
            "strikeOuts": 10,
            "sacFlies": 1,
            "atBats": 28,
            "plateAppearances": 37,
            "leftOnBase": 6,
        },
        "pitching": {"inningsPitched": "9.0", "outs": 27, "runs": runs, "hits": 5},
        "fielding": {"errors": 1},
    }
    if variant:
        del team_stats["batting"]["plateAppearances"]
        del team_stats["pitching"]["outs"]
        team_stats["pitching"]["inningsPitched"] = "8.2"
    return {
        "team": {"abbreviation": abbrev},
        "pitchers": [sp_id, rp_id],
        "batters": batter_ids,
        "players": players,
        "teamStats": team_stats,
    }


def _mlb_boxscore(*, variant: bool) -> dict[str, Any]:
    return {
        "teams": {
            "home": _mlb_side("LAD", 5, 801, 811, 1000, variant=variant),
            "away": _mlb_side("SD", 2, 802, 812, 2000, variant=variant),
        }
    }


def _npb_schedule_games() -> list[Any]:
    return [
        {
            "game_id": 2025060101,
            "game_date": "2025-06-01",
            "start_time_utc": "2025-06-01T09:00:00Z",
            "home_team": "阪神タイガース",
            "away_team": "読売ジャイアンツ",
            "venue": "甲子園",
            "game_state": "FINAL",
            "innings_played": 12,
            "home_runs": 2,
            "away_runs": 2,
            "home_sp_id": 9001,
            "away_sp_id": 9002,
            "home_sp_hand": "R",
            "away_sp_hand": "L",
        },
        {
            "id": 2025060102,
            "date": "2025-06-02",
            "home": "SOF",
            "away": "ORX",
            "venue_name": "松山坊っちゃんスタジアム",
            "status": "Finished",
            "home_score": 5,
            "away_score": 1,
            "uses_dh": False,
            "scheduled_innings": 9,
            "event_seq": 2,
            "market_home_decimal_odds": 1.8,
            "market_prob_home": 0.55,
        },
        {
            "id": 2025060103,
            "date": "2025-06-03",
            "home": "YOM",
            "away": "SOF",
            "status": "FUT",
            "home_sp_id": 1,
            "is_neutral_or_regional_venue": True,
        },
        {
            "game_id": 2025060104,
            "game_date": "2025-06-04",
            "home_team": "DEN",
            "away_team": "HAN",
            "game_state": "FINAL",
            "home_runs": 0,
            "away_runs": 3,
            "innings_played": 9,
        },
        {
            "game_id": 2025060105,
            "game_date": "2025-06-05",
            "home_team": "HAN",
            "away_team": "DEN",
            "game_state": "FINAL",
            "home_runs": 4,
            "away_runs": 4,
        },
        {"venue": "no id"},
        "junk",
    ]


def _npb_pitcher(pid: int, **extra: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "player_id": pid,
        "player_name": f"Pitcher {pid}",
        "pitch_hand": "R",
        "ip": "6.2",
        "batters_faced": 27,
        "pitches_thrown": 101,
        "hits_allowed": 5,
        "runs_allowed": 2,
        "er_allowed": 2,
        "bb_allowed": 1,
        "k_recorded": 9,
    }
    base.update(extra)
    return base


def _npb_batter(bid: int, slot: int | None, **extra: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "player_id": bid,
        "player_name": f"Batter {bid}",
        "bat_side": "L" if bid % 2 == 0 else "R",
        "position_group": "OF",
        "pa": 5,
        "ab": 4,
        "hits": 1,
        "doubles": 1 if bid % 3 == 0 else 0,
        "hr": 1 if bid % 4 == 0 else 0,
        "runs": 1,
        "rbi": 1,
        "bb": 1,
        "k": 1,
    }
    if slot is not None:
        base["batting_order_slot"] = slot
    base.update(extra)
    return base


def _npb_boxscore() -> dict[str, Any]:
    return {
        "home_team": "HAN",
        "away_team": "YOM",
        "home": {
            "runs": 2,
            "lob": 8,
            "errors": 1,
            "pitchers": [
                _npb_pitcher(9001, ip="8.0"),
                _npb_pitcher(9011, ip="4.0", pitch_hand="L"),
            ],
            "batters": [_npb_batter(9100 + s, s) for s in range(1, 10)],
        },
        "away": {
            "runs": 2,
            "pitchers": [_npb_pitcher(9002, ip="12.0")],
            "batters": [_npb_batter(9200 + s, s, bat_side="R") for s in range(1, 10)],
        },
    }


def _npb_boxscore_variant() -> dict[str, Any]:
    return {
        "home_team": "SOF",
        "away_team": "ORX",
        "home": {
            "pitchers": [
                _npb_pitcher(1, outs_pitched=14, h=3, r=1, er=1, hr=1, bb=2, ibb=1, hbp=1, so=4),
                _npb_pitcher(2, is_starter=True, innings_pitched="1.1", gb_count=2, fb_count=3),
                _npb_pitcher(3, xwoba_against=0.31, swstr_pct=0.12, avg_fastball_velo=94.1),
                {"player_name": "no id"},
                "junk",
            ],
            "batters": [
                _npb_batter(10, None, **{"2b": 1, "3b": 1, "h": 3, "so": 2, "r": 2}),
                _npb_batter(11, 3, is_starter=False, position_group="XX", bat_side="Q"),
                _npb_batter(12, None, xwoba=0.4, hard_hit_rate=0.5, barrel_rate=0.1, sf=1, sb=1),
                *[_npb_batter(20 + i, None) for i in range(9)],
                {"player_name": "no id"},
            ],
        },
        "away": {
            "runs": 0,
            "pitchers": [_npb_pitcher(4, ip="9.0")],
            "batters": [_npb_batter(30, 1, total_bases=6, ibb=1, hbp=1, cs=1, sb=2)],
        },
    }


def _statcast_pitches() -> pl.DataFrame:
    n = 8
    return pl.DataFrame(
        {
            "game_id": [101] * 6 + [102] * 2,
            "event_seq": [1] * n,
            "game_date": [date(2025, 5, 1)] * 6 + [date(2025, 5, 2)] * 2,
            "start_time_utc": [datetime(2025, 5, 1, 20, 0, tzinfo=UTC)] * 6
            + [datetime(2025, 5, 2, 20, 0, tzinfo=UTC)] * 2,
            "season": [2025] * n,
            "league": ["MLB"] * n,
            "pitcher_id": [501] * 4 + [502] * 2 + [501] * 2,
            "pitcher_team": ["LAD"] * 4 + ["SD"] * 2 + ["LAD"] * 2,
            "batter_id": [1001, 1001, 1002, 1002, 1003, 1003, 1004, 1004],
            "batter_team": ["SDP"] * 4 + ["LAD"] * 2 + ["SDP"] * 2,
            "pitch_type": ["FF", "SL", "FF", "CU", "SI", "CH", "SL", "CU"],
            "release_speed": [96.2, 87.5, 95.8, 81.0, 94.1, 85.0, 86.0, 80.0],
            "is_whiff": [False, True, False, False, True, True, False, False],
            "is_out_of_zone": [False, True, True, False, True, True, False, False],
            "is_swing": [True, True, False, True, True, True, False, False],
            "is_first_pitch": [True, False, True, False, True, False, True, False],
            "is_strike": [True, True, False, True, True, False, True, False],
            "launch_speed": [104.5, None, None, 98.2, 80.0, None, None, None],
            "launch_angle": [18.0, None, None, 12.0, 40.0, None, None, None],
            "is_barrel": [True, False, False, False, False, False, False, False],
            "estimated_woba_using_speedangle": [0.680, 0.0, 0.0, 0.420, 0.1, None, None, None],
        }
    )


def _check(name: str, value: Any) -> None:
    assert digest(value) == EXPECTED[name], name


def test_mlb_schedule_golden() -> None:
    _check("mlb_schedule", parse_mlb_schedule_payload(_mlb_schedule(), season=2025))
    _check("mlb_schedule_empty", parse_mlb_schedule_payload({}))


def test_mlb_schedule_team_logs_golden() -> None:
    _check("mlb_schedule_team_logs", parse_mlb_schedule_team_logs(_mlb_schedule(), season=2025))
    _check("mlb_schedule_team_logs_empty", parse_mlb_schedule_team_logs({"dates": []}))


def test_mlb_boxscore_golden() -> None:
    _check("mlb_boxscore", parse_mlb_boxscore_payload(_mlb_boxscore(variant=False), **_BOX_KW))
    _check(
        "mlb_boxscore_variant", parse_mlb_boxscore_payload(_mlb_boxscore(variant=True), **_BOX_KW)
    )
    _check("mlb_boxscore_empty", parse_mlb_boxscore_payload({}, **_BOX_KW))


def test_mlb_roster_golden() -> None:
    payload = {
        "roster": [
            {
                "person": {"id": 1, "fullName": "A One", "batSide": {"code": "L"}},
                "position": {"abbreviation": "SS"},
                "status": {"code": "A"},
            },
            {
                "person": {"id": 2, "pitchHand": {"code": "L"}},
                "position": {"abbreviation": "P"},
                "status": {"code": "D10"},
            },
            {"person": {"id": 3}, "status": "RM"},
            {"person": {}},
            "junk",
        ]
    }
    _check("mlb_roster", parse_mlb_roster_payload(payload, team="LAD"))


def test_npb_schedule_golden() -> None:
    _check(
        "npb_schedule",
        parse_npb_schedule_payload({"games": _npb_schedule_games()}, season=2025),
    )
    _check("npb_schedule_list", parse_npb_schedule_payload(_npb_schedule_games()[:3]))


def test_npb_boxscore_golden() -> None:
    kw = {**_BOX_KW, "game_id": 2025060101}
    _check("npb_boxscore", parse_npb_boxscore_payload(_npb_boxscore(), **kw))
    _check("npb_boxscore_variant", parse_npb_boxscore_payload(_npb_boxscore_variant(), **kw))


def test_npb_misc_golden() -> None:
    _check(
        "npb_roster",
        parse_npb_roster_payload(
            [
                {"player_id": 1, "team": "HAN", "position_group": "P"},
                {"player_id": 2, "position_group": "OF", "status_code": "farm"},
                {"player_name": "x"},
            ],
            team="YOM",
        ),
    )
    html = (
        '<a href="/bis/eng/2025/games/s2025060101.html">Tigers 3-2 Giants</a>'
        '<a href="/bis/eng/2025/games/s2025060102.html">Tigers - Giants</a>'
        '<a href="/bis/eng/2025/games/s2025060103.html">Tigers 1-1 Giants</a>'
    )
    _check("npb_calendar", parse_npb_calendar_html(html, season=2025))
    games = parse_npb_schedule_payload({"games": _npb_schedule_games()}, season=2025)
    _check("npb_team_logs", build_npb_team_logs_from_games(games))


def test_statcast_micro_golden() -> None:
    _check("statcast_micro", aggregate_statcast_pitches_to_micro_logs(_statcast_pitches()))
    _check("statcast_micro_empty", aggregate_statcast_pitches_to_micro_logs(pl.DataFrame()))
