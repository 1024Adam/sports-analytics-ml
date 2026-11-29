"""Silver table loading for the football predictor.

Split out of `models/predictor.py`; `FootballMatchupPredictor._load_silver` caches the bundle.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import polars as pl

from sports_ml.config import Settings
from sports_ml.sports.football.features.pipeline import load_football_game_weather


@dataclass
class SilverBundle:
    games: pl.DataFrame
    team_logs: pl.DataFrame
    qb_logs: pl.DataFrame
    player_logs: pl.DataFrame | None
    availability: pl.DataFrame | None
    draft_picks: pl.DataFrame | None
    names: dict[int, str]
    incumbents: dict[str, int]
    snap_logs: pl.DataFrame | None
    weather: pl.DataFrame
    micro_logs: pl.DataFrame | None
    player_micro: pl.DataFrame | None


def read_optional(path: Path) -> pl.DataFrame | None:
    return pl.read_parquet(path) if path.exists() else None


def load_silver(settings: Settings) -> SilverBundle:
    """Read every Silver/raw table the predictor needs (raises if games or logs are missing)."""
    silver = settings.paths.silver_dir / "football"
    games_path = silver / "games.parquet"
    if not games_path.exists():
        raise FileNotFoundError(
            f"No Silver football games found at '{games_path}'. "
            "Run 'sports-ml ingest --sport football --league nfl' first."
        )
    games = pl.read_parquet(games_path)
    team_logs = read_optional(silver / "team_game_logs.parquet")
    qb_logs = read_optional(silver / "qb_game_logs.parquet")
    if team_logs is None or qb_logs is None:
        raise FileNotFoundError("Silver team/QB game logs are missing; re-run ingestion.")
    player_logs = read_optional(silver / "player_game_logs.parquet")
    names: dict[int, str] = {}
    if player_logs is not None and not player_logs.is_empty():
        for r in (
            player_logs.filter(pl.col("player_id").is_not_null())
            .select("player_id", "player_name")
            .unique(subset=["player_id"], keep="last")
            .iter_rows(named=True)
        ):
            names[int(r["player_id"])] = str(r["player_name"] or "")
    latest = (
        qb_logs.join(
            games.filter(pl.col("game_state") == "FINAL").select("game_id", "start_time_utc"),
            on="game_id",
        )
        .sort("start_time_utc", "dropbacks")
        .group_by("team", maintain_order=True)
        .last()
    )
    incumbents = {str(r["team"]): int(r["qb_id"]) for r in latest.iter_rows(named=True)}
    draft_path = settings.paths.raw_dir / "football" / "nflverse" / "draft_picks.parquet"
    return SilverBundle(
        games=games,
        team_logs=team_logs,
        qb_logs=qb_logs,
        player_logs=player_logs,
        availability=read_optional(silver / "team_week_availability.parquet"),
        draft_picks=read_optional(draft_path),
        names=names,
        incumbents=incumbents,
        snap_logs=read_optional(silver / "snap_game_logs.parquet"),
        weather=load_football_game_weather(settings, games),
        micro_logs=read_optional(silver / "team_pbp_micro_logs.parquet"),
        player_micro=read_optional(silver / "player_pbp_micro_logs.parquet"),
    )
