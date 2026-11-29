"""Stage 2 skater and goalie projections for a hockey matchup (`models/predictor/players.py`)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import polars as pl

from sports_ml.config import Settings
from sports_ml.core.modeling.registry import ModelMetadata, ModelRegistry
from sports_ml.sports.hockey.features.goalie import resolve_team_starting_goalie_features
from sports_ml.sports.hockey.models.prediction_types import PlayerMatchupProjections
from sports_ml.sports.hockey.models.predictor.roster import (
    enrich_goalie_names,
    select_active_team_skaters,
    select_active_team_starting_goalie,
)
from sports_ml.sports.hockey.models.stage2_player import Stage2PlayerProjectionModel


@dataclass(frozen=True)
class MatchupContext:
    """Stage 1 forecast and request context shared by the Stage 2 projection steps."""

    home_code: str
    away_code: str
    game_date: date
    game_id_val: int | None
    home_prob: float
    away_prob: float
    exp_home_g: float
    exp_away_g: float
    s1_pred_df: pl.DataFrame
    offline: bool


def project_players(
    settings: Settings,
    metadata: ModelMetadata,
    stage2_model: Stage2PlayerProjectionModel | None,
    ctx: MatchupContext,
    stage2_df: pl.DataFrame,
    goalie_feat_df: pl.DataFrame,
) -> PlayerMatchupProjections | None:
    """Stage 2 skater and goalie projections conditioned on the Stage 1 matchup forecast."""
    if stage2_model is None or not stage2_model.is_fitted:
        raise RuntimeError(
            "Stage 2 player projections requested (--include-players), "
            "but no Stage 2 model is present in the bundle. "
            "Run 'sports-ml train --sport hockey --include-stage2'."
        )
    if stage2_df.is_empty():
        return None

    skater_preds, home_skaters, away_skaters = _project_skaters(
        settings, metadata, stage2_model, ctx, stage2_df
    )
    if not goalie_feat_df.is_empty():
        goalies_pred = _project_goalies(settings, stage2_model, ctx, goalie_feat_df, skater_preds)
    else:
        goalies_pred = pl.DataFrame()

    return PlayerMatchupProjections(
        home_skaters=home_skaters,
        away_skaters=away_skaters,
        goalies=goalies_pred,
    )


def _project_skaters(
    settings: Settings,
    metadata: ModelMetadata,
    stage2_model: Stage2PlayerProjectionModel,
    ctx: MatchupContext,
    stage2_df: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    home_code, away_code = ctx.home_code, ctx.away_code
    matchup_skaters = stage2_df.filter(
        (pl.col("game_id") == ctx.game_id_val) & pl.col("team").is_in([home_code, away_code])
    )
    if matchup_skaters.is_empty():
        # Use each team's active current-season roster skaters conditioned on Stage 1
        home_latest = select_active_team_skaters(
            settings,
            stage2_df,
            home_code,
            away_code,
            True,
            ctx.game_id_val,
            ctx.game_date,
            offline=ctx.offline,
        )
        away_latest = select_active_team_skaters(
            settings,
            stage2_df,
            away_code,
            home_code,
            False,
            ctx.game_id_val,
            ctx.game_date,
            offline=ctx.offline,
        )
        matchup_skaters = pl.concat([home_latest, away_latest], how="vertical")

    conditioned_skaters = matchup_skaters.with_columns(
        pl.when(pl.col("team") == home_code)
        .then(pl.lit(ctx.home_prob))
        .otherwise(pl.lit(ctx.away_prob))
        .alias("stage1_team_win_prob"),
        pl.when(pl.col("team") == home_code)
        .then(pl.lit(ctx.exp_home_g))
        .otherwise(pl.lit(ctx.exp_away_g))
        .alias("stage1_expected_team_goals"),
    )

    ModelRegistry.validate_features(
        conditioned_skaters,
        metadata,
        stage=2,
        enforce_column_order=True,
    )

    skater_preds = stage2_model.predict(conditioned_skaters)
    home_skaters = skater_preds.filter(pl.col("team") == home_code).sort(
        "proj_points", descending=True
    )
    away_skaters = skater_preds.filter(pl.col("team") == away_code).sort(
        "proj_points", descending=True
    )
    return skater_preds, home_skaters, away_skaters


def _project_goalies(
    settings: Settings,
    stage2_model: Stage2PlayerProjectionModel,
    ctx: MatchupContext,
    goalie_feat_df: pl.DataFrame,
    skater_preds: pl.DataFrame,
) -> pl.DataFrame:
    home_code, away_code = ctx.home_code, ctx.away_code
    starters = resolve_team_starting_goalie_features(goalie_feat_df)
    matchup_g = starters.filter(
        (pl.col("game_id") == ctx.game_id_val) & pl.col("team").is_in([home_code, away_code])
    )
    if matchup_g.is_empty():
        home_g = select_active_team_starting_goalie(
            settings,
            starters,
            home_code,
            away_code,
            True,
            ctx.game_id_val,
            ctx.game_date,
            offline=ctx.offline,
        )
        away_g = select_active_team_starting_goalie(
            settings,
            starters,
            away_code,
            home_code,
            False,
            ctx.game_id_val,
            ctx.game_date,
            offline=ctx.offline,
        )
        matchup_g = pl.concat([home_g, away_g], how="vertical")
    goalies_pred = stage2_model.predict_goalies(
        matchup_g,
        skater_projections_df=skater_preds,
        stage1_predictions_df=ctx.s1_pred_df,
    )
    return enrich_goalie_names(
        settings,
        goalies_pred,
        [home_code, away_code],
        offline=ctx.offline,
    )
