"""Structured matchup prediction output types (`models/prediction_types.py`)."""

from __future__ import annotations

from datetime import date

import polars as pl
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field


class PlayerMatchupProjections(BaseModel):
    """Container for Stage 2 skater and goalie projection DataFrames."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    home_skaters: pl.DataFrame
    away_skaters: pl.DataFrame
    goalies: pl.DataFrame


class MatchupPrediction(BaseModel):
    """Structured Stage 1 (mandatory) and Stage 2 (optional) matchup prediction output."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    game_id: int | None = None
    game_date: date
    start_time_utc: AwareDatetime | None = None
    home_team: str
    away_team: str
    home_win_prob: float
    away_win_prob: float
    expected_home_goals: float
    expected_away_goals: float
    market_prob_home: float | None = None
    market_prob_away: float | None = None
    market_home_decimal_odds: float | None = None
    market_away_decimal_odds: float | None = None
    home_goalie_status: str = "PROJECTED_HEURISTIC"
    away_goalie_status: str = "PROJECTED_HEURISTIC"
    latest_silver_game_date: str | None = None
    has_moneypuck_xg: bool = True
    warnings: list[str] = Field(default_factory=list)
    player_projections: PlayerMatchupProjections | None = None
