"""Offline nflverse payload builders (schedule, pbp, rosters) and a mock HTTP transport."""

from __future__ import annotations

import io
from datetime import UTC, datetime

import httpx
import polars as pl

QB_KC = "00-0033873"
QB_KC_BACKUP = "00-0099001"
QB_DET = "00-0033106"
QB_WAS = "00-0037077"
QB_WAS_BACKUP = "00-0033999"


def gsis_int(gsis: str) -> int:
    return int(gsis.split("-")[1])


def game_row(
    game_id: str,
    game_type: str,
    gameday: str,
    gametime: str | None,
    home_score: int | None,
    away_score: int | None,
    *,
    location: str = "Home",
    stadium_id: str = "KAN00",
    overtime: int | None = 0,
    home_ml: float | None = None,
    away_ml: float | None = None,
    spread: float | None = None,
    total: float | None = None,
    home_qb: str | None = None,
    away_qb: str | None = None,
) -> dict[str, object]:
    season, week, away, home = game_id.split("_")
    return {
        "game_id": game_id,
        "season": int(season),
        "game_type": game_type,
        "week": int(week),
        "gameday": gameday,
        "weekday": "Sunday",
        "gametime": gametime,
        "away_team": away,
        "away_score": away_score,
        "home_team": home,
        "home_score": home_score,
        "location": location,
        "result": None,
        "total": None,
        "overtime": overtime,
        "old_game_id": None,
        "home_moneyline": home_ml,
        "away_moneyline": away_ml,
        "spread_line": spread,
        "total_line": total,
        "roof": "outdoors",
        "surface": "grass",
        "temp": 71.0,
        "wind": 6.0,
        "away_qb_id": away_qb,
        "home_qb_id": home_qb,
        "stadium_id": stadium_id,
        "stadium": "fixture",
    }


def schedule_frame() -> pl.DataFrame:
    rows = [
        game_row(
            "2023_01_DET_KC",
            "REG",
            "2023-09-07",
            "20:20",
            20,
            21,
            home_ml=-190,
            away_ml=160,
            spread=4.0,
            total=53.0,
            home_qb="00-0000001",
            away_qb=QB_DET,
        ),
        game_row("2023_01_ARI_WAS", "REG", "2023-09-10", "13:00", 20, 16, stadium_id="WAS00"),
        game_row(
            "2023_05_TEN_CLE", "REG", "2023-10-08", "13:00", 20, 20, stadium_id="CLE00", overtime=1
        ),
        game_row(
            "2023_05_JAX_ATL",
            "REG",
            "2023-10-08",
            "09:30",
            23,
            7,
            location="Neutral",
            stadium_id="LON00",
        ),
        game_row("2023_19_MIA_KC", "WC", "2024-01-13", "16:30", 26, 7),
        game_row("2023_20_GB_SF", "DIV", "2024-01-20", "15:00", 24, 21, stadium_id="SFO01"),
        game_row("2023_21_DET_SF", "CON", "2024-01-28", "15:00", 34, 31, stadium_id="SFO01"),
        game_row(
            "2023_22_SF_KC",
            "SB",
            "2024-02-11",
            "18:30",
            25,
            22,
            location="Neutral",
            stadium_id="VEG00",
            overtime=1,
        ),
        game_row("2023_00_BUF_NYJ", "PRE", "2023-08-12", "19:00", 10, 3),
        game_row("2019_01_DEN_OAK", "REG", "2019-09-09", "22:00", 24, 16, stadium_id="OAK00"),
        game_row("2015_02_WAS_STL", "REG", "2015-09-20", None, 10, 24, stadium_id="STL00"),
        game_row(
            "2026_09_BUF_MIA",
            "REG",
            "2026-11-08",
            "13:00",
            None,
            None,
            stadium_id="MIA00",
            overtime=None,
        ),
    ]
    return pl.DataFrame(rows, infer_schema_length=None)


def play_row(
    game_id: str,
    team: str,
    play_id: int,
    play_type: str,
    *,
    epa: float | None = None,
    success: int | None = None,
    yards: float | None = None,
    pass_: int = 0,
    rush: int = 0,
    dropback: int = 0,
    qb: str | None = None,
    sack: int = 0,
    interception: int = 0,
    penalty: int = 0,
    penalty_team: str | None = None,
    penalty_yards: float | None = None,
    drive: int | None = 1,
    top: str | None = "2:30",
    cpoe: float | None = None,
    air_yards: float | None = None,
    pass_attempt: int = 0,
    wp: float | None = 0.5,
    down: int | None = 1,
    drive_result: str | None = "Punt",
    yardline_100: float | None = 60.0,
) -> dict[str, object]:
    return {
        "wp": wp,
        "down": down,
        "qb_kneel": 0,
        "qb_spike": 0,
        "yardline_100": yardline_100,
        "fixed_drive_result": drive_result,
        "fumble": 0,
        "game_id": game_id,
        "play_id": play_id,
        "posteam": team,
        "defteam": None,
        "play_type": play_type,
        "epa": epa,
        "success": success,
        "yards_gained": yards,
        "pass": pass_,
        "rush": rush,
        "qb_dropback": dropback,
        "id": qb,
        "sack": sack,
        "interception": interception,
        "fumble_lost": 0,
        "penalty": penalty,
        "penalty_team": penalty_team,
        "penalty_yards": penalty_yards,
        "drive": drive,
        "drive_time_of_possession": top,
        "cpoe": cpoe,
        "air_yards": air_yards,
        "qb_scramble": 0,
        "pass_attempt": pass_attempt,
    }


def pbp_frame() -> pl.DataFrame:
    g = "2023_01_DET_KC"
    rows = [
        play_row(
            g,
            "KC",
            1,
            "pass",
            epa=1.0,
            success=1,
            yards=10,
            pass_=1,
            dropback=1,
            qb=QB_KC,
            cpoe=5.0,
            air_yards=8,
            pass_attempt=1,
        ),
        play_row(g, "KC", 2, "run", epa=-0.2, success=0, yards=2, rush=1),
        play_row(
            g, "KC", 3, "pass", epa=-2.0, success=0, yards=-7, pass_=1, dropback=1, qb=QB_KC, sack=1
        ),
        play_row(
            g,
            "KC",
            4,
            "pass",
            epa=0.5,
            success=1,
            yards=6,
            pass_=1,
            dropback=1,
            qb=QB_KC_BACKUP,
            drive=2,
            top="1:30",
            pass_attempt=1,
        ),
        play_row(g, "KC", 5, "punt", drive=2, top="1:30"),
        play_row(
            g,
            "KC",
            6,
            "no_play",
            penalty=1,
            penalty_team="KC",
            penalty_yards=10,
            drive=2,
            top="1:30",
        ),
        play_row(
            g,
            "DET",
            7,
            "pass",
            epa=0.3,
            success=1,
            yards=12,
            pass_=1,
            dropback=1,
            qb=QB_DET,
            drive=3,
            top="3:00",
            pass_attempt=1,
        ),
        play_row(g, "DET", 8, "run", epa=-0.1, success=0, yards=1, rush=1, drive=3, top="3:00"),
        play_row(
            g,
            "DET",
            9,
            "pass",
            epa=-4.0,
            success=0,
            yards=0,
            pass_=1,
            dropback=1,
            qb=QB_DET,
            interception=1,
            drive=3,
            top="3:00",
            pass_attempt=1,
        ),
    ]
    g2 = "2023_01_ARI_WAS"
    rows += [
        play_row(
            g2,
            "WAS",
            1,
            "pass",
            epa=0.2,
            success=1,
            yards=5,
            pass_=1,
            dropback=1,
            qb=QB_WAS,
            pass_attempt=1,
        ),
        play_row(g2, "ARI", 2, "run", epa=0.1, success=1, yards=4, rush=1, drive=2, top="1:00"),
    ]
    return pl.DataFrame(rows, infer_schema_length=None)


def player_stats_frame() -> pl.DataFrame:
    base = {
        "player_display_name": "x",
        "position": "QB",
        "attempts": 30,
        "passing_yards": 250.0,
        "passing_tds": 2,
        "interceptions": 1,
        "carries": 2,
        "rushing_yards": 5.0,
        "rushing_tds": 0,
        "receptions": 0,
        "targets": 0,
        "receiving_yards": 0.0,
        "receiving_tds": 0,
    }
    rows = [
        {**base, "player_id": QB_WAS, "recent_team": "WAS", "season": 2023, "week": 1},
        {**base, "player_id": "00-0030001", "recent_team": "OAK", "season": 2019, "week": 1},
    ]
    return pl.DataFrame(rows)


def snap_counts_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "game_id": ["2023_01_ARI_WAS"],
            "season": [2023],
            "week": [1],
            "team": ["WAS"],
            "pfr_player_id": ["PFR_WAS_QB"],
            "offense_snaps": [60.0],
            "offense_pct": [0.97],
        }
    )


def players_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {"gsis_id": [QB_WAS], "pfr_id": ["PFR_WAS_QB"], "display_name": ["x"], "position": ["QB"]}
    )


def was_availability_inputs() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    injuries = pl.DataFrame(
        {
            "season": [2023, 2023],
            "week": [1, 1],
            "team": ["WAS", "WAS"],
            "gsis_id": [QB_WAS, QB_WAS],
            "position": ["QB", "QB"],
            "report_status": [None, "Questionable"],
            "practice_status": ["Limited Participation in Practice", None],
            "date_modified": [
                datetime(2023, 9, 7, 20, 0, tzinfo=UTC),
                datetime(2023, 9, 8, 19, 0, tzinfo=UTC),
            ],
        },
        schema_overrides={"report_status": pl.Utf8, "practice_status": pl.Utf8},
    )
    depth = pl.DataFrame(
        {
            "season": [2023, 2023],
            "week": [1, 1],
            "club_code": ["WAS", "WAS"],
            "gsis_id": [QB_WAS, QB_WAS_BACKUP],
            "depth_team": ["1", "2"],
            "position": ["QB", "QB"],
            "formation": ["Offense", "Offense"],
        }
    )
    weekly = pl.DataFrame(
        {
            "season": [2023],
            "week": [1],
            "team": ["WAS"],
            "gsis_id": [QB_WAS],
            "position": ["QB"],
            "status": ["INA"],
        }
    )
    return injuries, depth, weekly


def parquet_bytes(df: pl.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.write_parquet(buf)
    return buf.getvalue()


def csv_bytes(df: pl.DataFrame) -> bytes:
    return df.write_csv().encode("utf-8")


def nflverse_routes() -> dict[str, bytes]:
    base = "https://github.com/nflverse/nflverse-data/releases/download"
    injuries, depth, weekly = was_availability_inputs()
    return {
        "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv": csv_bytes(
            schedule_frame()
        ),
        f"{base}/pbp/play_by_play_2023.parquet": parquet_bytes(pbp_frame()),
        f"{base}/stats_player/stats_player_week_2023.parquet": parquet_bytes(player_stats_frame()),
        f"{base}/injuries/injuries_2023.parquet": parquet_bytes(injuries),
        f"{base}/depth_charts/depth_charts_2023.parquet": parquet_bytes(depth),
        f"{base}/weekly_rosters/roster_weekly_2023.parquet": parquet_bytes(weekly),
        f"{base}/players/players.parquet": parquet_bytes(players_frame()),
    }


def nflverse_transport(
    routes: dict[str, bytes], hits: list[str] | None = None
) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if hits is not None:
            hits.append(url)
        if url in routes:
            return httpx.Response(200, content=routes[url])
        return httpx.Response(404)

    return httpx.MockTransport(handler)
