"""Pre-game lineup resolution, confidence warnings and result assembly (baseball predictor)."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

import polars as pl

from sports_ml.sports.baseball.constants import BaseballLeague
from sports_ml.sports.baseball.ingestion.lineups import (
    BaseballPreGameLineupResolver,
    ResolvedBaseballTeamLineup,
)
from sports_ml.sports.baseball.models.prediction_types import (
    BaseballMatchupPrediction,
    BaseballPlayerMatchupProjections,
)


def resolve_pregame_lineups(
    p_row: dict[str, Any],
    home_code: str,
    away_code: str,
    *,
    pitcher_logs_df: pl.DataFrame,
    batter_logs_df: pl.DataFrame,
    games_df: pl.DataFrame,
    cutoff_utc: datetime,
) -> tuple[ResolvedBaseballTeamLineup, ResolvedBaseballTeamLineup]:
    """Resolve 2-Tier pre-game starters and 1-9 lineups for both clubs."""
    h_prob_sp = int(p_row["home_sp_id"]) if p_row.get("home_sp_id") is not None else None
    a_prob_sp = int(p_row["away_sp_id"]) if p_row.get("away_sp_id") is not None else None
    h_prob_hand = str(p_row.get("home_sp_hand") or "R").upper()
    a_prob_hand = str(p_row.get("away_sp_hand") or "R").upper()

    home_resolved = BaseballPreGameLineupResolver.resolve_team_lineup(
        home_code,
        opposing_sp_hand=a_prob_hand,
        probable_sp_id=h_prob_sp,
        probable_sp_hand=h_prob_hand,
        pitcher_logs_df=pitcher_logs_df,
        batter_logs_df=batter_logs_df,
        games_df=games_df,
        before_time_utc=cutoff_utc,
    )
    away_resolved = BaseballPreGameLineupResolver.resolve_team_lineup(
        away_code,
        opposing_sp_hand=home_resolved.starting_pitcher_hand,
        probable_sp_id=a_prob_sp,
        probable_sp_hand=a_prob_hand,
        pitcher_logs_df=pitcher_logs_df,
        batter_logs_df=batter_logs_df,
        games_df=games_df,
        before_time_utc=cutoff_utc,
    )
    return home_resolved, away_resolved


def prediction_warnings(
    p_row: dict[str, Any],
    home_code: str,
    away_code: str,
    home_resolved: ResolvedBaseballTeamLineup,
    away_resolved: ResolvedBaseballTeamLineup,
) -> list[str]:
    """Pre-game confidence warnings (projected starters/lineups, venue, cross-league priors)."""
    warnings: list[str] = []
    if home_resolved.starter_status == "ROTATION_PROJECTED_SP":
        warnings.append(
            f"{home_code}: Starting pitcher projected from rotation cycle "
            f"(SP ID {home_resolved.starting_pitcher_id})."
        )
    if away_resolved.starter_status == "ROTATION_PROJECTED_SP":
        warnings.append(
            f"{away_code}: Starting pitcher projected from rotation cycle "
            f"(SP ID {away_resolved.starting_pitcher_id})."
        )
    if home_resolved.lineup_status != "CONFIRMED_LINEUP_1_9":
        warnings.append(
            f"{home_code}: Batting order 1-9 using {home_resolved.lineup_status} "
            f"vs {away_resolved.starting_pitcher_hand}HP."
        )
    if away_resolved.lineup_status != "CONFIRMED_LINEUP_1_9":
        warnings.append(
            f"{away_code}: Batting order 1-9 using {away_resolved.lineup_status} "
            f"vs {home_resolved.starting_pitcher_hand}HP."
        )
    if float(p_row.get("is_neutral_or_regional_flag") or 0.0) >= 0.5:
        warnings.append(
            f"Venue notice: Neutral/provincial or displaced stadium "
            f"({p_row.get('venue_id', 'REGIONAL')})."
        )
    if (
        float(p_row.get("home_sp_is_cross_league_prior") or 0.0) >= 0.5
        or float(p_row.get("away_sp_is_cross_league_prior") or 0.0) >= 0.5
    ):
        warnings.append("Cross-league translation prior (NPB <-> MLB) active for starting pitcher.")
    return warnings


def assemble_prediction(
    p_row: dict[str, Any],
    *,
    gid: int | None,
    event_seq: int,
    resolved_lg: BaseballLeague,
    game_date: date,
    start_time_utc: datetime | None = None,
    home_code: str,
    away_code: str,
    home_resolved: ResolvedBaseballTeamLineup,
    away_resolved: ResolvedBaseballTeamLineup,
    latest_date_str: str | None,
    warnings: list[str],
    player_proj: BaseballPlayerMatchupProjections | None,
) -> BaseballMatchupPrediction:
    """Combine Stage 1 outputs, resolved lineups and warnings into a `BaseballMatchupPrediction`."""
    return BaseballMatchupPrediction(
        game_id=gid,
        event_seq=event_seq,
        league=resolved_lg,
        game_date=game_date,
        start_time_utc=start_time_utc,
        home_team=home_code,
        away_team=away_code,
        home_win_prob=float(p_row["home_win_prob"]),
        draw_prob=float(p_row["draw_prob"]),
        away_win_prob=float(p_row["away_win_prob"]),
        home_dnb_prob=float(p_row["home_dnb_prob"]),
        away_dnb_prob=float(p_row["away_dnb_prob"]),
        expected_home_runs=float(p_row["expected_home_runs"]),
        expected_away_runs=float(p_row["expected_away_runs"]),
        home_sp_id=home_resolved.starting_pitcher_id,
        away_sp_id=away_resolved.starting_pitcher_id,
        home_sp_hand=home_resolved.starting_pitcher_hand,
        away_sp_hand=away_resolved.starting_pitcher_hand,
        home_starter_status=home_resolved.starter_status,
        away_starter_status=away_resolved.starter_status,
        home_lineup_status=home_resolved.lineup_status,
        away_lineup_status=away_resolved.lineup_status,
        latest_silver_game_date=latest_date_str,
        has_statcast_metrics=resolved_lg == "MLB",
        warnings=warnings,
        player_projections=player_proj,
    )
