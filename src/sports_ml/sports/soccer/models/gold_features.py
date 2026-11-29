"""Gold EPL Stage 1 / Stage 2 feature-matrix builder over Silver Parquet (`gold_features.py`)."""

from __future__ import annotations

import polars as pl

from sports_ml.config import Settings
from sports_ml.core.data.cache import resolve_cache_read_path
from sports_ml.core.data.tables import write_gold_tables
from sports_ml.sports.soccer.features.goalkeeper import build_goalkeeper_rolling_features
from sports_ml.sports.soccer.features.player import build_soccer_stage2_player_features
from sports_ml.sports.soccer.features.team import (
    build_soccer_stage1_match_features,
    build_soccer_team_rolling_features,
)
from sports_ml.sports.soccer.ingestion.fpl_api import (
    FPLAPIClient,
    parse_bootstrap_squad_df,
)


def build_and_persist_soccer_gold_features(
    settings: Settings,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Build and write Gold EPL Stage 1 and Stage 2 feature matrices from Silver Parquet tables."""
    silver_dir = settings.paths.silver_dir / "soccer"
    gold_dir = settings.paths.gold_dir / "soccer"
    gold_dir.mkdir(parents=True, exist_ok=True)

    matches_path = silver_dir / "matches.parquet"
    teams_path = silver_dir / "team_match_logs.parquet"
    outfield_path = silver_dir / "outfield_match_logs.parquet"
    gk_path = silver_dir / "gk_match_logs.parquet"
    all_comp_path = silver_dir / "club_all_competitions_schedule.parquet"
    shot_micro_path = silver_dir / "team_shot_micro_logs.parquet"

    if not matches_path.exists() or not teams_path.exists():
        raise FileNotFoundError(
            f"Silver Parquet tables not found in '{silver_dir}'. "
            "Run 'sports-ml ingest --sport soccer' first."
        )

    matches_df = pl.read_parquet(matches_path)
    team_logs_df = pl.read_parquet(teams_path)
    outfield_logs_df = pl.read_parquet(outfield_path) if outfield_path.exists() else pl.DataFrame()
    gk_logs_df = pl.read_parquet(gk_path) if gk_path.exists() else pl.DataFrame()
    all_comp_df = pl.read_parquet(all_comp_path) if all_comp_path.exists() else None
    shot_micro_df = pl.read_parquet(shot_micro_path) if shot_micro_path.exists() else None

    # Load cached FPL bootstrap squad metadata if available
    squad_meta_df: pl.DataFrame | None = None
    bootstrap_cache = resolve_cache_read_path(
        settings.paths.raw_dir / "fpl_api" / "bootstrap_static.json.gz"
    )
    if bootstrap_cache is not None:
        try:
            fpl_client = FPLAPIClient(cache_dir=settings.paths.raw_dir / "fpl_api")
            bootstrap = fpl_client.fetch_bootstrap_static(ttl_seconds=None)
            squad_meta_df = parse_bootstrap_squad_df(bootstrap)
        except Exception:
            squad_meta_df = None

    team_feat_df = build_soccer_team_rolling_features(
        team_logs_df,
        all_comp_schedule_df=all_comp_df,
        team_shot_micro_logs=shot_micro_df,
    )
    gk_feat_df = (
        build_goalkeeper_rolling_features(gk_logs_df)
        if not gk_logs_df.is_empty()
        else pl.DataFrame()
    )
    stage1_df = build_soccer_stage1_match_features(
        matches_df,
        team_logs_df,
        outfield_logs_df if not outfield_logs_df.is_empty() else None,
        gk_logs_df if not gk_logs_df.is_empty() else None,
        all_comp_schedule_df=all_comp_df,
        team_shot_micro_logs=shot_micro_df,
        team_rolling_features=team_feat_df,
        gk_rolling_features=gk_feat_df,
    )
    stage2_df = (
        build_soccer_stage2_player_features(
            outfield_logs_df,
            team_feat_df,
            gk_feat_df,
            squad_metadata_df=squad_meta_df,
        )
        if not outfield_logs_df.is_empty()
        else pl.DataFrame()
    )

    gold_tables = {"stage1_match_features.parquet": stage1_df}
    if not stage2_df.is_empty():
        gold_tables["stage2_player_features.parquet"] = stage2_df
    write_gold_tables(gold_dir, gold_tables)

    return stage1_df, stage2_df, team_feat_df, gk_feat_df
