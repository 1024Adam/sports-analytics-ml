"""Stage 2 outfield + goalkeeper matchup projections for the EPL predictor."""

from __future__ import annotations

from datetime import date

import polars as pl
from pydantic import BaseModel, ConfigDict

from sports_ml.core.modeling.registry import ModelMetadata, ModelRegistry
from sports_ml.sports.soccer.features.goalkeeper import resolve_team_starting_gk_features
from sports_ml.sports.soccer.ingestion.lineups import ResolvedSoccerTeamLineup
from sports_ml.sports.soccer.models.stage2_player import Stage2SoccerPlayerModel


class SoccerPlayerMatchupProjections(BaseModel):
    """Container for Stage 2 outfield and goalkeeper projection DataFrames."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    home_outfield: pl.DataFrame
    away_outfield: pl.DataFrame
    goalkeepers: pl.DataFrame


def select_active_team_outfield(
    stage2_df: pl.DataFrame,
    team_code: str,
    opp_code: str,
    is_home: bool,
    match_id: int,
    match_date: date,
    active_outfield_ids: list[int],
) -> pl.DataFrame:
    team_rows = stage2_df.filter(pl.col("team") == team_code)
    if team_rows.is_empty():
        return team_rows

    latest_per_player = (
        team_rows.sort(["start_time_utc", "player_id"])
        .unique(subset=["player_id"], keep="last")
        .filter(pl.col("availability_weight") > 0.0)
    )
    if active_outfield_ids:
        filtered = latest_per_player.filter(pl.col("player_id").is_in(active_outfield_ids))
        if not filtered.is_empty():
            latest_per_player = filtered

    latest_per_player = latest_per_player.sort("rolling_minutes", descending=True).head(15)
    return latest_per_player.with_columns(
        pl.lit(match_id, dtype=pl.Int64).alias("match_id"),
        pl.lit(match_id, dtype=pl.Int64).alias("event_id"),
        pl.lit(match_date, dtype=pl.Date).alias("match_date"),
        pl.lit(opp_code, dtype=pl.Utf8).alias("opponent"),
        pl.lit(is_home, dtype=pl.Boolean).alias("is_home"),
    )


def select_active_team_gk(
    starters_df: pl.DataFrame,
    team_code: str,
    opp_code: str,
    is_home: bool,
    match_id: int,
    match_date: date,
    starting_gk_id: int,
) -> pl.DataFrame:
    team_gks = starters_df.filter(pl.col("team") == team_code)
    if team_gks.is_empty():
        return team_gks
    exact_gk = team_gks.filter(pl.col("player_id") == starting_gk_id)
    chosen = exact_gk.tail(1) if not exact_gk.is_empty() else team_gks.tail(1)
    return chosen.with_columns(
        pl.lit(match_id, dtype=pl.Int64).alias("match_id"),
        pl.lit(match_id, dtype=pl.Int64).alias("event_id"),
        pl.lit(match_date, dtype=pl.Date).alias("match_date"),
        pl.lit(opp_code, dtype=pl.Utf8).alias("opponent"),
        pl.lit(is_home, dtype=pl.Boolean).alias("is_home"),
    )


def project_goalkeepers(
    stage2_model: Stage2SoccerPlayerModel,
    gk_feat_df: pl.DataFrame,
    outfield_preds: pl.DataFrame,
    s1_pred_df: pl.DataFrame,
    *,
    home_code: str,
    away_code: str,
    match_id: int,
    match_date: date,
    home_lineup: ResolvedSoccerTeamLineup,
    away_lineup: ResolvedSoccerTeamLineup,
) -> pl.DataFrame:
    if gk_feat_df.is_empty():
        return pl.DataFrame()

    starters = resolve_team_starting_gk_features(gk_feat_df)
    g_ev_col = "match_id" if "match_id" in starters.columns else "event_id"
    matchup_gk = starters.filter(
        (pl.col(g_ev_col) == match_id) & pl.col("team").is_in([home_code, away_code])
    )
    if matchup_gk.is_empty():
        h_gk = select_active_team_gk(
            starters,
            home_code,
            away_code,
            True,
            match_id,
            match_date,
            home_lineup.starting_gk_id,
        )
        a_gk = select_active_team_gk(
            starters,
            away_code,
            home_code,
            False,
            match_id,
            match_date,
            away_lineup.starting_gk_id,
        )
        matchup_gk = pl.concat([h_gk, a_gk], how="vertical")
    return stage2_model.predict_goalkeepers(
        matchup_gk,
        outfield_projections_df=outfield_preds,
        stage1_predictions_df=s1_pred_df,
    )


def project_players(
    stage2_model: Stage2SoccerPlayerModel | None,
    metadata: ModelMetadata,
    *,
    stage2_df: pl.DataFrame,
    gk_feat_df: pl.DataFrame,
    home_code: str,
    away_code: str,
    match_id: int | None,
    match_date: date,
    home_lineup: ResolvedSoccerTeamLineup,
    away_lineup: ResolvedSoccerTeamLineup,
    stage1_probs: tuple[float, float, float],
    stage1_goals: tuple[float, float],
    s1_pred_df: pl.DataFrame,
) -> SoccerPlayerMatchupProjections | None:
    """Stage 2 outfield + goalkeeper projections conditioned on the Stage 1 outcome."""
    if stage2_model is None or not stage2_model.is_fitted:
        raise RuntimeError(
            "Stage 2 player projections requested (--include-players), "
            "but no Stage 2 model is present in the bundle. "
            "Run 'sports-ml train --sport soccer --include-stage2'."
        )
    if stage2_df.is_empty() or match_id is None:
        return None

    s2_ev_col = "match_id" if "match_id" in stage2_df.columns else "event_id"
    matchup_outfield = stage2_df.filter(
        (pl.col(s2_ev_col) == match_id) & pl.col("team").is_in([home_code, away_code])
    )
    if matchup_outfield.is_empty():
        home_out = select_active_team_outfield(
            stage2_df,
            home_code,
            away_code,
            True,
            match_id,
            match_date,
            home_lineup.active_outfield_ids,
        )
        away_out = select_active_team_outfield(
            stage2_df,
            away_code,
            home_code,
            False,
            match_id,
            match_date,
            away_lineup.active_outfield_ids,
        )
        matchup_outfield = pl.concat([home_out, away_out], how="vertical")

    home_prob, draw_prob, away_prob = stage1_probs
    exp_home_g, exp_away_g = stage1_goals
    conditioned_outfield = matchup_outfield.with_columns(
        pl.when(pl.col("team") == home_code)
        .then(pl.lit(home_prob))
        .otherwise(pl.lit(away_prob))
        .alias("stage1_team_win_prob"),
        pl.lit(draw_prob, dtype=pl.Float64).alias("stage1_draw_prob"),
        pl.when(pl.col("team") == home_code)
        .then(pl.lit(exp_home_g))
        .otherwise(pl.lit(exp_away_g))
        .alias("stage1_expected_team_goals"),
    )

    ModelRegistry.validate_features(
        conditioned_outfield,
        metadata,
        stage=2,
        enforce_column_order=True,
    )

    outfield_preds = stage2_model.predict(conditioned_outfield)
    home_outfield = outfield_preds.filter(pl.col("team") == home_code).sort(
        "proj_goal_involvements", descending=True
    )
    away_outfield = outfield_preds.filter(pl.col("team") == away_code).sort(
        "proj_goal_involvements", descending=True
    )

    gks_pred = project_goalkeepers(
        stage2_model,
        gk_feat_df,
        outfield_preds,
        s1_pred_df,
        home_code=home_code,
        away_code=away_code,
        match_id=match_id,
        match_date=match_date,
        home_lineup=home_lineup,
        away_lineup=away_lineup,
    )

    return SoccerPlayerMatchupProjections(
        home_outfield=home_outfield,
        away_outfield=away_outfield,
        goalkeepers=gks_pred,
    )
