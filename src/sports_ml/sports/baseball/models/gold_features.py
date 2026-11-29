"""Gold Stage 1 / Stage 2 baseball feature build from Silver Parquet (`models/gold_features.py`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Final

import polars as pl

from sports_ml.config import Settings
from sports_ml.sports.baseball.features.player import (
    build_baseball_stage2_batter_features,
    build_baseball_stage2_pitcher_features,
)
from sports_ml.sports.baseball.features.team import (
    build_baseball_stage1_game_features,
)

_GoldFeatures = tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]
_GOLD_CACHE: dict[tuple[Any, ...], _GoldFeatures] = {}
_SILVER_INPUTS: Final[tuple[str, ...]] = (
    "games.parquet",
    "team_game_logs.parquet",
    "pitcher_game_logs.parquet",
    "batter_game_logs.parquet",
)


def _silver_signature(silver_dir: Path, league: str) -> tuple[Any, ...]:
    parts: list[Any] = [str(silver_dir), league.strip().upper()]
    for name in _SILVER_INPUTS:
        path = silver_dir / name
        if path.exists():
            st = path.stat()
            parts.append((name, st.st_size, st.st_mtime_ns))
        else:
            parts.append((name, None, None))
    return tuple(parts)


def build_and_persist_baseball_gold_features(
    settings: Settings,
    *,
    league: str = "all",
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Build and persist Gold Baseball Stage 1 and Stage 2 feature matrices from Silver Parquet.

    The build is a pure function of the Silver tables, so the result is reused in-process
    until any Silver input changes (e.g. across the games of one `predict` run).
    """
    silver_dir = settings.paths.silver_dir / "baseball"
    gold_dir = settings.paths.gold_dir / "baseball"
    signature = _silver_signature(silver_dir, league)
    cached = _GOLD_CACHE.get(signature)
    if cached is not None and (gold_dir / "stage1_game_features.parquet").exists():
        return cached
    result = _build_and_persist_baseball_gold_features(settings, league=league)
    _GOLD_CACHE.clear()
    _GOLD_CACHE[signature] = result
    return result


def _build_and_persist_baseball_gold_features(
    settings: Settings,
    *,
    league: str,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    silver_dir = settings.paths.silver_dir / "baseball"
    gold_dir = settings.paths.gold_dir / "baseball"
    gold_dir.mkdir(parents=True, exist_ok=True)

    games_path = silver_dir / "games.parquet"
    teams_path = silver_dir / "team_game_logs.parquet"
    pitchers_path = silver_dir / "pitcher_game_logs.parquet"
    batters_path = silver_dir / "batter_game_logs.parquet"

    if not games_path.exists() or not teams_path.exists():
        raise FileNotFoundError(
            f"Baseball Silver Parquet tables not found in '{silver_dir}'. "
            "Run 'sports-ml ingest --sport baseball' first."
        )

    games_df = pl.read_parquet(games_path)
    team_logs_df = pl.read_parquet(teams_path)
    pitcher_logs_df = pl.read_parquet(pitchers_path) if pitchers_path.exists() else pl.DataFrame()
    batter_logs_df = pl.read_parquet(batters_path) if batters_path.exists() else pl.DataFrame()

    lg_filter = league.strip().upper()
    if lg_filter in {"MLB", "NPB"}:
        games_df = games_df.filter(pl.col("league") == lg_filter)
        team_logs_df = team_logs_df.filter(pl.col("league") == lg_filter)
        if not pitcher_logs_df.is_empty() and "league" in pitcher_logs_df.columns:
            pitcher_logs_df = pitcher_logs_df.filter(pl.col("league") == lg_filter)
        if not batter_logs_df.is_empty() and "league" in batter_logs_df.columns:
            batter_logs_df = batter_logs_df.filter(pl.col("league") == lg_filter)

    stage1_df = build_baseball_stage1_game_features(
        games_df,
        team_logs_df,
        pitcher_logs_df if not pitcher_logs_df.is_empty() else None,
        batter_logs_df if not batter_logs_df.is_empty() else None,
    )
    stage2_batters_df = (
        build_baseball_stage2_batter_features(
            games_df,
            batter_logs_df,
            stage1_df,
        )
        if not batter_logs_df.is_empty()
        else pl.DataFrame()
    )
    stage2_pitchers_df = (
        build_baseball_stage2_pitcher_features(
            games_df,
            pitcher_logs_df,
            stage1_df,
        )
        if not pitcher_logs_df.is_empty()
        else pl.DataFrame()
    )

    stage1_df.write_parquet(gold_dir / "stage1_game_features.parquet", compression="zstd")
    if not stage2_batters_df.is_empty():
        stage2_batters_df.write_parquet(
            gold_dir / "stage2_batter_features.parquet", compression="zstd"
        )
    if not stage2_pitchers_df.is_empty():
        stage2_pitchers_df.write_parquet(
            gold_dir / "stage2_pitcher_features.parquet", compression="zstd"
        )

    return stage1_df, stage2_batters_df, stage2_pitchers_df
