"""Unified two-stage EPL soccer matchup predictor service (`soccer/models/predictor/predictor.py`).

Exposes `SoccerMatchupPredictor.predict_matchup(..., include_players=...)` and
`predict_date(...)`, surfaces pre-match confidence warnings (unconfirmed starting XI
vs. confirmed lineup, doubtful players with `chance_of_playing < 75%`, promoted-club
early-season prior, Understat lag fallback), appends to
`data/predictions/soccer_predictions.parquet`, and scores the live prediction ledger
against completed Silver EPL matches (`1X2` RPS, Log Loss, Brier Score, ECE).
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import polars as pl
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from sports_ml.config import Settings
from sports_ml.core.data.cache import resolve_cache_read_path
from sports_ml.core.data.concurrency import LoadOnceCache
from sports_ml.core.modeling.predictor import (
    ScheduleMatchupPredictor,
    ScheduleSpec,
    append_ledger_row,
)
from sports_ml.core.modeling.registry import ModelMetadata, ModelRegistry
from sports_ml.sports.soccer.constants import normalize_soccer_club
from sports_ml.sports.soccer.ingestion.fpl_api import (
    FPLAPIClient,
    parse_bootstrap_squad_df,
)
from sports_ml.sports.soccer.ingestion.lineups import (
    ResolvedSoccerTeamLineup,
    SoccerPreMatchLineupResolver,
)
from sports_ml.sports.soccer.models.gold_features import build_and_persist_soccer_gold_features
from sports_ml.sports.soccer.models.ledger_scoring import (
    load_soccer_scored_games,
    score_soccer_prediction_ledger,
)
from sports_ml.sports.soccer.models.matchup_row import synthesize_matchup_row_if_missing
from sports_ml.sports.soccer.models.player_projections import (
    SoccerPlayerMatchupProjections,
    project_players,
)
from sports_ml.sports.soccer.models.predictor.inputs import (
    collect_confidence_warnings,
    resolve_matchup_market_odds,
)
from sports_ml.sports.soccer.models.stage1 import Stage1SoccerMatchModel
from sports_ml.sports.soccer.models.stage2_player import Stage2SoccerPlayerModel

__all__ = [
    "SoccerMatchupPrediction",
    "SoccerMatchupPredictor",
    "SoccerPlayerMatchupProjections",
    "build_and_persist_soccer_gold_features",
    "load_soccer_scored_games",
    "score_soccer_prediction_ledger",
]


class SoccerMatchupPrediction(BaseModel):
    """Structured Stage 1 (`1X2` + goals) and Stage 2 (optional) EPL matchup prediction."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    match_id: int | None = None
    match_date: date
    start_time_utc: AwareDatetime | None = None
    home_team: str
    away_team: str
    home_win_prob: float
    draw_prob: float
    away_win_prob: float
    expected_home_goals: float
    expected_away_goals: float
    market_prob_home: float | None = None
    market_prob_draw: float | None = None
    market_prob_away: float | None = None
    market_home_decimal_odds: float | None = None
    market_draw_decimal_odds: float | None = None
    market_away_decimal_odds: float | None = None
    home_lineup_status: str = "HEURISTIC_XI"
    away_lineup_status: str = "HEURISTIC_XI"
    latest_silver_match_date: str | None = None
    has_understat_xg: bool = True
    warnings: list[str] = Field(default_factory=list)
    player_projections: SoccerPlayerMatchupProjections | None = None


class SoccerMatchupPredictor(
    ScheduleMatchupPredictor[
        Stage1SoccerMatchModel, Stage2SoccerPlayerModel, SoccerMatchupPrediction
    ]
):
    """Unified two-stage inference service for EPL soccer matchups."""

    schedule = ScheduleSpec(
        sport="soccer",
        table="matches.parquet",
        noun="matches",
        date_col="match_date",
        sort_cols=("match_date", "start_time_utc", "match_id"),
        ingest_hint="Run 'sports-ml ingest --sport soccer' first.",
    )

    def __init__(
        self,
        *,
        metadata: ModelMetadata,
        stage1_model: Stage1SoccerMatchModel,
        stage2_model: Stage2SoccerPlayerModel | None = None,
        settings: Settings | None = None,
    ) -> None:
        super().__init__(
            metadata=metadata,
            stage1_model=stage1_model,
            stage2_model=stage2_model,
            settings=settings,
        )
        self._live_odds_cache: LoadOnceCache[date, pl.DataFrame] = LoadOnceCache()

    def _load_cached_squad_df(self) -> pl.DataFrame | None:
        bootstrap_cache = resolve_cache_read_path(
            self.settings.paths.raw_dir / "fpl_api" / "bootstrap_static.json.gz"
        )
        if bootstrap_cache is None:
            return None
        try:
            fpl_client = FPLAPIClient(cache_dir=self.settings.paths.raw_dir / "fpl_api")
            bootstrap = fpl_client.fetch_bootstrap_static(ttl_seconds=None)
            return parse_bootstrap_squad_df(bootstrap)
        except Exception:
            return None

    def _append_to_prediction_ledger(self, pred: SoccerMatchupPrediction) -> Path:
        ledger_dir = self.settings.paths.predictions_dir
        ledger_dir.mkdir(parents=True, exist_ok=True)
        ledger_path = ledger_dir / "soccer_predictions.parquet"

        new_row = pl.DataFrame(
            {
                "predicted_at_utc": [datetime.now(tz=UTC)],
                "model_version": [self.metadata.model_version],
                "schema_sha256": [self.metadata.schema_sha256],
                "match_id": [int(pred.match_id) if pred.match_id is not None else -1],
                "match_date": [pred.match_date],
                "home_team": [pred.home_team],
                "away_team": [pred.away_team],
                "home_win_prob": [pred.home_win_prob],
                "draw_prob": [pred.draw_prob],
                "away_win_prob": [pred.away_win_prob],
                "expected_home_goals": [pred.expected_home_goals],
                "expected_away_goals": [pred.expected_away_goals],
                "market_prob_home": [pred.market_prob_home],
                "market_prob_draw": [pred.market_prob_draw],
                "market_prob_away": [pred.market_prob_away],
                "market_home_decimal_odds": [pred.market_home_decimal_odds],
                "market_draw_decimal_odds": [pred.market_draw_decimal_odds],
                "market_away_decimal_odds": [pred.market_away_decimal_odds],
                "home_lineup_status": [pred.home_lineup_status],
                "away_lineup_status": [pred.away_lineup_status],
                "included_stage2": [pred.player_projections is not None],
            }
        )
        append_ledger_row(
            ledger_path,
            new_row,
            how="diagonal_relaxed",
            dedupe_subset=["match_date", "home_team", "away_team", "model_version"],
        )
        return ledger_path

    def _resolve_lineups(
        self,
        home_code: str,
        away_code: str,
        squad_df: pl.DataFrame | None,
        stage2_df: pl.DataFrame,
        gk_feat_df: pl.DataFrame,
    ) -> tuple[ResolvedSoccerTeamLineup, ResolvedSoccerTeamLineup]:
        resolver = SoccerPreMatchLineupResolver()
        home_lineup = resolver.resolve_team_lineup(
            home_code,
            squad_df=squad_df,
            historical_outfield_logs=stage2_df if not stage2_df.is_empty() else None,
            historical_gk_logs=gk_feat_df if not gk_feat_df.is_empty() else None,
        )
        away_lineup = resolver.resolve_team_lineup(
            away_code,
            squad_df=squad_df,
            historical_outfield_logs=stage2_df if not stage2_df.is_empty() else None,
            historical_gk_logs=gk_feat_df if not gk_feat_df.is_empty() else None,
        )
        return home_lineup, away_lineup

    def _predict_stage1(
        self, matchup_row: pl.DataFrame
    ) -> tuple[pl.DataFrame, dict[str, Any], int | None, float, float, float, float, float]:
        """Validate the schema; return `(preds, row, match_id, P(H), P(D), P(A), E[Gh], E[Ga])`."""
        ModelRegistry.validate_features(
            matchup_row,
            self.metadata,
            stage=1,
            enforce_column_order=True,
        )

        s1_pred_df = self.stage1_model.predict(matchup_row)
        p_row = s1_pred_df.row(0, named=True)
        ev_col = "match_id" if "match_id" in s1_pred_df.columns else "event_id"
        match_id_val = int(p_row[ev_col]) if p_row.get(ev_col) is not None else None
        home_prob = float(p_row["home_win_prob"])
        draw_prob = float(p_row["draw_prob"])
        away_prob = float(p_row["away_win_prob"])
        exp_home_g = float(p_row["expected_home_goals"])
        exp_away_g = float(p_row["expected_away_goals"])
        return (
            s1_pred_df,
            p_row,
            match_id_val,
            home_prob,
            draw_prob,
            away_prob,
            exp_home_g,
            exp_away_g,
        )

    def predict_matchup(
        self,
        home_team: str,
        away_team: str,
        match_date: date,
        *,
        include_players: bool = False,
        offline: bool = False,
        persist_ledger: bool = True,
        _gold_bundle: tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame] | None = None,
    ) -> SoccerMatchupPrediction:
        """Predict calibrated Stage 1 `1X2` probabilities and optional Stage 2 projections."""
        _ = offline
        home_code = normalize_soccer_club(home_team)
        away_code = normalize_soccer_club(away_team)

        stage1_df, stage2_df, team_feat_df, gk_feat_df = (
            _gold_bundle if _gold_bundle is not None else self.prediction_inputs()
        )
        matchup_row = synthesize_matchup_row_if_missing(stage1_df, home_code, away_code, match_date)

        squad_df = self._load_cached_squad_df()
        home_lineup, away_lineup = self._resolve_lineups(
            home_code, away_code, squad_df, stage2_df, gk_feat_df
        )

        (
            s1_pred_df,
            p_row,
            match_id_val,
            home_prob,
            draw_prob,
            away_prob,
            exp_home_g,
            exp_away_g,
        ) = self._predict_stage1(matchup_row)

        warnings, latest_silver_date, has_us = collect_confidence_warnings(
            team_feat_df,
            gk_feat_df,
            squad_df,
            home_code,
            away_code,
            home_lineup.lineup_status,
            away_lineup.lineup_status,
            home_lineup.doubtful_player_ids,
            away_lineup.doubtful_player_ids,
        )

        player_projections: SoccerPlayerMatchupProjections | None = None
        if include_players:
            player_projections = project_players(
                self.stage2_model,
                self.metadata,
                stage2_df=stage2_df,
                gk_feat_df=gk_feat_df,
                home_code=home_code,
                away_code=away_code,
                match_id=match_id_val,
                match_date=match_date,
                home_lineup=home_lineup,
                away_lineup=away_lineup,
                stage1_probs=(home_prob, draw_prob, away_prob),
                stage1_goals=(exp_home_g, exp_away_g),
                s1_pred_df=s1_pred_df,
            )

        (
            mkt_p_home,
            mkt_p_draw,
            mkt_p_away,
            mkt_d_home,
            mkt_d_draw,
            mkt_d_away,
        ) = resolve_matchup_market_odds(
            p_row,
            home_code,
            away_code,
            match_date,
            offline=offline,
            live_odds_cache=self._live_odds_cache,
        )

        pred_obj = SoccerMatchupPrediction(
            match_id=match_id_val,
            match_date=match_date,
            start_time_utc=self._scheduled_start_time(home_code, away_code, match_date),
            home_team=home_code,
            away_team=away_code,
            home_win_prob=home_prob,
            draw_prob=draw_prob,
            away_win_prob=away_prob,
            expected_home_goals=exp_home_g,
            expected_away_goals=exp_away_g,
            market_prob_home=mkt_p_home,
            market_prob_draw=mkt_p_draw,
            market_prob_away=mkt_p_away,
            market_home_decimal_odds=mkt_d_home,
            market_draw_decimal_odds=mkt_d_draw,
            market_away_decimal_odds=mkt_d_away,
            home_lineup_status=home_lineup.lineup_status,
            away_lineup_status=away_lineup.lineup_status,
            latest_silver_match_date=latest_silver_date,
            has_understat_xg=has_us,
            warnings=warnings,
            player_projections=player_projections,
        )

        if persist_ledger:
            self._append_to_prediction_ledger(pred_obj)

        return pred_obj

    def _normalize_team(self, team: str) -> str:
        return normalize_soccer_club(team)

    def _build_gold_bundle(self) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
        return build_and_persist_soccer_gold_features(self.settings)

    def _gold_input_paths(self) -> list[Path]:
        # The Gold build also reads cached FPL squad metadata (gzip or legacy uncompressed).
        bootstrap = self.settings.paths.raw_dir / "fpl_api" / "bootstrap_static.json.gz"
        return [
            *super()._gold_input_paths(),
            bootstrap,
            bootstrap.with_suffix(""),
        ]

    def _predict_one(
        self,
        *,
        home_team: str,
        away_team: str,
        day: date,
        include_players: bool,
        offline: bool,
        persist_ledger: bool,
        gold_bundle: tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame] | None,
    ) -> SoccerMatchupPrediction:
        return self.predict_matchup(
            home_team=home_team,
            away_team=away_team,
            match_date=day,
            include_players=include_players,
            offline=offline,
            persist_ledger=persist_ledger,
            _gold_bundle=gold_bundle,
        )

    def predict_date(
        self,
        match_date: date,
        *,
        include_players: bool = False,
        matchup_filter: str | None = None,
        offline: bool = False,
        persist_ledger: bool = True,
    ) -> list[SoccerMatchupPrediction]:
        """Predict all scheduled EPL matches on `match_date` (or a specific `AWAY@HOME` filter)."""
        return self._predict_slate(
            match_date,
            include_players=include_players,
            matchup_filter=matchup_filter,
            offline=offline,
            persist_ledger=persist_ledger,
        )

    def predict_team_next_games(
        self,
        team: str,
        n_games: int = 1,
        *,
        from_date: date | None = None,
        include_players: bool = False,
        offline: bool = False,
        persist_ledger: bool = True,
    ) -> list[SoccerMatchupPrediction]:
        """Predict the next `n_games` scheduled EPL matches for `team` in chronological order."""
        return self._predict_team_next(
            team,
            n_games,
            from_date=from_date,
            include_players=include_players,
            offline=offline,
            persist_ledger=persist_ledger,
        )
