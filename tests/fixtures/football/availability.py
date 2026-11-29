"""Synthetic snap-count and availability-snapshot builders for football feature tests."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import polars as pl

from sports_ml.sports.football.constants import SILVER_FOOTBALL_AVAILABILITY_SCHEMA
from tests.fixtures.football.synthetic import TEAMS, SyntheticSilver

# (slot, position, offense_pct, defense_pct) for a 32-player synthetic snap-count roster
ROSTER: list[tuple[str, str, float, float]] = [
    ("OL1", "T", 1.0, 0.0),
    ("OL2", "G", 1.0, 0.0),
    ("OL3", "C", 1.0, 0.0),
    ("OL4", "G", 1.0, 0.0),
    ("OL5", "T", 1.0, 0.0),
    ("OL6", "T", 0.1, 0.0),
    ("DE1", "DE", 0.0, 0.95),
    ("DE2", "DE", 0.0, 0.85),
    ("DT1", "DT", 0.0, 0.8),
    ("DT2", "DT", 0.0, 0.7),
    ("DT3", "DT", 0.0, 0.2),
    ("OLB1", "OLB", 0.0, 0.9),
    ("ILB1", "ILB", 0.0, 0.9),
    ("ILB2", "ILB", 0.0, 0.8),
    ("LB3", "LB", 0.0, 0.3),
    ("CB1", "CB", 0.0, 0.98),
    ("CB2", "CB", 0.0, 0.95),
    ("CB3", "CB", 0.0, 0.9),
    ("CB4", "CB", 0.0, 0.2),
    ("S1", "S", 0.0, 0.99),
    ("S2", "FS", 0.0, 0.95),
    ("S3", "SS", 0.0, 0.3),
    ("QB1", "QB", 1.0, 0.0),
    ("QB2", "QB", 0.0, 0.0),
    ("RB1", "RB", 0.6, 0.0),
    ("RB2", "RB", 0.4, 0.0),
    ("WR1", "WR", 0.9, 0.0),
    ("WR2", "WR", 0.85, 0.0),
    ("WR3", "WR", 0.7, 0.0),
    ("WR4", "WR", 0.2, 0.0),
    ("TE1", "TE", 0.8, 0.0),
    ("TE2", "TE", 0.3, 0.0),
]
SLOT_ORDER = [r[0] for r in ROSTER]


def pid(team: str, slot: str) -> int:
    return 10_000 + TEAMS.index(team) * 100 + SLOT_ORDER.index(slot)


def snap_logs(
    silver: SyntheticSilver,
    *,
    no_snaps: frozenset[tuple[int, int]] = frozenset(),
    only_final: bool = True,
) -> pl.DataFrame:
    """Snap logs per team-game; `no_snaps` lists `(game_id, player_id)` who did not play."""
    rows: list[dict[str, Any]] = []
    games = silver.games.filter(pl.col("game_state") == "FINAL") if only_final else silver.games
    for g in games.iter_rows(named=True):
        for team in (g["home_team"], g["away_team"]):
            for slot, pos, off, dfn in ROSTER:
                p = pid(team, slot)
                out = (int(g["game_id"]), p) in no_snaps
                rows.append(
                    {
                        "game_id": g["game_id"],
                        "event_seq": g["event_seq"],
                        "start_time_utc": g["start_time_utc"],
                        "season": g["season"],
                        "week": g["week"],
                        "team": team,
                        "player_id": p,
                        "position": pos,
                        "offense_snaps": 0 if out else round(off * 65),
                        "offense_pct": off,
                        "defense_snaps": 0 if out else round(dfn * 65),
                        "defense_pct": dfn,
                    }
                )
    return pl.DataFrame(
        rows,
        schema={
            "game_id": pl.Int64,
            "event_seq": pl.Int32,
            "start_time_utc": pl.Datetime("us", "UTC"),
            "season": pl.Int32,
            "week": pl.Int16,
            "team": pl.Utf8,
            "player_id": pl.Int64,
            "position": pl.Utf8,
            "offense_snaps": pl.Int16,
            "offense_pct": pl.Float64,
            "defense_snaps": pl.Int16,
            "defense_pct": pl.Float64,
        },
    )


def avail_row(
    game: dict[str, Any],
    team: str,
    player: int,
    source: str,
    stamp: datetime,
    *,
    position: str = "T",
    report: str | None = None,
    practice: str | None = None,
    rank: int | None = None,
    inactive: bool = False,
) -> dict[str, Any]:
    return {
        "as_of_time_utc": stamp,
        "game_id": game["game_id"],
        "season": game["season"],
        "week": game["week"],
        "team": team,
        "player_id": player,
        "position": position,
        "source": source,
        "report_status": report,
        "practice_status": practice,
        "depth_rank": rank,
        "is_inactive": inactive,
    }


def avail_frame(rows: list[dict[str, Any]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=SILVER_FOOTBALL_AVAILABILITY_SCHEMA)


def team_games(silver: SyntheticSilver, team: str) -> list[dict[str, Any]]:
    return (
        silver.games.filter((pl.col("home_team") == team) | (pl.col("away_team") == team))
        .sort("start_time_utc")
        .to_dicts()
    )
