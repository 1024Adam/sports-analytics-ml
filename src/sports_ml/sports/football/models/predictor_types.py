"""Structured prediction types for the football matchup predictor.

Split out of `models/predictor.py`, which re-exports every public name here.
"""

from __future__ import annotations

from datetime import date, datetime

import polars as pl
from pydantic import BaseModel, ConfigDict, Field


class FootballQBCard(BaseModel):
    """Starting-QB summary for one side of a matchup."""

    model_config = ConfigDict(frozen=True)

    team: str
    qb_id: int | None = None
    qb_name: str | None = None
    status: str = "QB_UNCERTAIN"
    p_starts: float | None = None
    source: str = "none"
    is_backup: bool = False
    is_debut: bool = False
    qb_value: float | None = None


class FootballPlayerMatchupProjections(BaseModel):
    """Stage 2 projections for both teams (QB / RB / WR / TE rows)."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    home: pl.DataFrame
    away: pl.DataFrame


class FootballMatchupPrediction(BaseModel):
    """Structured Stage 1 (2-way win probability + expected score) and Stage 2 prediction."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    game_id: int
    season: int
    week: int
    season_type: str
    game_date: date
    start_time_utc: datetime
    game_state: str
    home_team: str
    away_team: str
    home_win_prob: float
    away_win_prob: float
    expected_home_score: float
    expected_away_score: float
    expected_margin: float
    expected_total: float
    home_qb: FootballQBCard
    away_qb: FootballQBCard
    warnings: list[str] = Field(default_factory=list)
    player_projections: FootballPlayerMatchupProjections | None = None
    # Evaluation-only market context at prediction time (never a model input)
    market_spread_home: float | None = None
    market_total_points: float | None = None
    market_prob_home: float | None = None
