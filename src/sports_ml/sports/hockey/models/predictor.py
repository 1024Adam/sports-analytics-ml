"""Unified two-stage NHL matchup predictor service (`models/predictor.py`).

Exposes `HockeyMatchupPredictor.predict_matchup(..., include_players=...)` and
`predict_date(...)`, surfaces pre-prediction confidence warnings (starting goalie
confirmation status, data freshness, MoneyPuck fallback, and Bayesian shrinkage
flags), appends to `data/predictions/hockey_predictions.parquet`, and scores the
live prediction ledger against completed Silver games.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl

from sports_ml.config import Settings, get_settings
from sports_ml.core.registry import ModelMetadata, ModelRegistry
from sports_ml.sports.hockey.constants import normalize_tricode
from sports_ml.sports.hockey.features.goalie import (
    build_goalie_rolling_features,
    resolve_team_starting_goalie_features,
)
from sports_ml.sports.hockey.features.player import build_stage2_player_features
from sports_ml.sports.hockey.features.team import (
    build_stage1_game_features,
    build_team_rolling_features,
)
from sports_ml.sports.hockey.models.prediction_types import (
    MatchupPrediction,
    PlayerMatchupProjections,
)
from sports_ml.sports.hockey.models.predictor_inputs import (
    append_to_prediction_ledger,
    collect_confidence_warnings,
    resolve_matchup_goalie_statuses,
    resolve_matchup_market_odds,
    score_prediction_ledger,
    synthesize_matchup_row_if_missing,
)
from sports_ml.sports.hockey.models.predictor_roster import (
    enrich_goalie_names,
    select_active_team_skaters,
    select_active_team_starting_goalie,
)
from sports_ml.sports.hockey.models.stage1_game import Stage1GameOutcomeModel
from sports_ml.sports.hockey.models.stage2_player import Stage2PlayerProjectionModel

__all__ = [
    "HockeyMatchupPredictor",
    "MatchupPrediction",
    "PlayerMatchupProjections",
    "build_and_persist_gold_features",
    "score_prediction_ledger",
]


@dataclass(frozen=True)
class _MatchupContext:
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


def build_and_persist_gold_features(
    settings: Settings,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Build and write Gold Stage 1 and Stage 2 feature matrices from Silver Parquet tables."""
    silver_dir = settings.paths.silver_dir / "hockey"
    gold_dir = settings.paths.gold_dir / "hockey"
    gold_dir.mkdir(parents=True, exist_ok=True)

    games_path = silver_dir / "games.parquet"
    teams_path = silver_dir / "team_game_logs.parquet"
    skaters_path = silver_dir / "skater_game_logs.parquet"
    goalies_path = silver_dir / "goalie_game_logs.parquet"
    team_micro_path = silver_dir / "team_pbp_micro_logs.parquet"
    skater_micro_path = silver_dir / "skater_pbp_micro_logs.parquet"

    if not games_path.exists() or not teams_path.exists():
        raise FileNotFoundError(
            f"Silver Parquet tables not found in '{silver_dir}'. Run 'sports-ml ingest' first."
        )

    games_df = pl.read_parquet(games_path)
    team_logs_df = pl.read_parquet(teams_path)
    skater_logs_df = pl.read_parquet(skaters_path) if skaters_path.exists() else pl.DataFrame()
    goalie_logs_df = pl.read_parquet(goalies_path) if goalies_path.exists() else pl.DataFrame()
    team_micro_df = pl.read_parquet(team_micro_path) if team_micro_path.exists() else None
    skater_micro_df = pl.read_parquet(skater_micro_path) if skater_micro_path.exists() else None

    team_feat_df = build_team_rolling_features(team_logs_df, team_pbp_micro_logs=team_micro_df)
    goalie_feat_df = (
        build_goalie_rolling_features(goalie_logs_df)
        if not goalie_logs_df.is_empty()
        else pl.DataFrame()
    )
    stage1_df = build_stage1_game_features(
        games_df,
        team_logs_df,
        skater_logs_df if not skater_logs_df.is_empty() else None,
        goalie_logs_df if not goalie_logs_df.is_empty() else None,
        team_pbp_micro_logs=team_micro_df,
    )
    stage2_df = (
        build_stage2_player_features(
            skater_logs_df,
            team_feat_df,
            goalie_feat_df,
            skater_pbp_micro_logs=skater_micro_df,
        )
        if not skater_logs_df.is_empty()
        else pl.DataFrame()
    )

    stage1_df.write_parquet(gold_dir / "stage1_game_features.parquet", compression="zstd")
    if not stage2_df.is_empty():
        stage2_df.write_parquet(gold_dir / "stage2_player_features.parquet", compression="zstd")

    return stage1_df, stage2_df, team_feat_df, goalie_feat_df


class HockeyMatchupPredictor:
    """Unified two-stage inference service for NHL matchups."""

    def __init__(
        self,
        *,
        metadata: ModelMetadata,
        stage1_model: Stage1GameOutcomeModel,
        stage2_model: Stage2PlayerProjectionModel | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.metadata = metadata
        self.stage1_model = stage1_model
        self.stage2_model = stage2_model
        self.settings = settings or get_settings()
        self._live_odds_cache: dict[date, pl.DataFrame] = {}

    @classmethod
    def from_artifacts(
        cls,
        artifact_dir: str | Path,
        *,
        settings: Settings | None = None,
    ) -> HockeyMatchupPredictor:
        """Load a fingerprinted model bundle from `artifact_dir`."""
        bundle = ModelRegistry.load_bundle(artifact_dir)
        resolved_settings = settings or get_settings(root_dir=bundle.bundle_dir.parents[2])
        return cls(
            metadata=bundle.metadata,
            stage1_model=bundle.stage1_model,
            stage2_model=bundle.stage2_model,
            settings=resolved_settings,
        )

    def _append_to_prediction_ledger(self, prediction: MatchupPrediction) -> Path:
        """Append prediction record to `data/predictions/hockey_predictions.parquet`."""
        return append_to_prediction_ledger(self.settings, self.metadata, prediction)

    def predict_matchup(
        self,
        home_team: str,
        away_team: str,
        game_date: date,
        include_players: bool = False,
        *,
        home_goalie_status: str | None = None,
        away_goalie_status: str | None = None,
        offline: bool = False,
        persist_ledger: bool = True,
        _gold_bundle: tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame] | None = None,
    ) -> MatchupPrediction:
        """Predict Stage 1 calibrated win probability and optional Stage 2 player projections."""
        home_code = normalize_tricode(home_team)
        away_code = normalize_tricode(away_team)

        stage1_df, stage2_df, team_feat_df, goalie_feat_df = (
            _gold_bundle
            if _gold_bundle is not None
            else build_and_persist_gold_features(self.settings)
        )

        matchup_row_df = synthesize_matchup_row_if_missing(
            stage1_df, home_code, away_code, game_date
        )

        # Validate live input feature schema against saved metadata.json SHA-256 fingerprint
        ModelRegistry.validate_features(
            matchup_row_df,
            self.metadata,
            stage=1,
            enforce_column_order=True,
        )

        s1_pred_df = self.stage1_model.predict(matchup_row_df)
        s1_row = s1_pred_df.row(0, named=True)
        game_id_val = int(s1_row["game_id"]) if s1_row.get("game_id") is not None else None
        home_prob = float(s1_row["home_win_prob"])
        away_prob = float(s1_row["away_win_prob"])
        exp_home_g = float(s1_row["expected_home_goals"])
        exp_away_g = float(s1_row["expected_away_goals"])

        resolved_home_status, resolved_away_status = resolve_matchup_goalie_statuses(
            self.settings,
            game_id_val,
            game_date,
            home_code,
            away_code,
            goalie_feat_df,
            home_goalie_status_override=home_goalie_status,
            away_goalie_status_override=away_goalie_status,
            offline=offline,
        )

        warnings, latest_silver_date, has_mp = collect_confidence_warnings(
            team_feat_df,
            goalie_feat_df,
            home_code,
            away_code,
            resolved_home_status,
            resolved_away_status,
        )

        player_projections: PlayerMatchupProjections | None = None
        if include_players:
            ctx = _MatchupContext(
                home_code=home_code,
                away_code=away_code,
                game_date=game_date,
                game_id_val=game_id_val,
                home_prob=home_prob,
                away_prob=away_prob,
                exp_home_g=exp_home_g,
                exp_away_g=exp_away_g,
                s1_pred_df=s1_pred_df,
                offline=offline,
            )
            player_projections = self._project_players(ctx, stage2_df, goalie_feat_df)

        mkt_p_home, mkt_p_away, mkt_d_home, mkt_d_away = resolve_matchup_market_odds(
            self.settings,
            self._live_odds_cache,
            s1_row,
            home_code,
            away_code,
            game_date,
            offline=offline,
        )

        pred_obj = MatchupPrediction(
            game_id=game_id_val,
            game_date=game_date,
            home_team=home_code,
            away_team=away_code,
            home_win_prob=home_prob,
            away_win_prob=away_prob,
            expected_home_goals=exp_home_g,
            expected_away_goals=exp_away_g,
            market_prob_home=mkt_p_home,
            market_prob_away=mkt_p_away,
            market_home_decimal_odds=mkt_d_home,
            market_away_decimal_odds=mkt_d_away,
            home_goalie_status=resolved_home_status,
            away_goalie_status=resolved_away_status,
            latest_silver_game_date=latest_silver_date,
            has_moneypuck_xg=has_mp,
            warnings=warnings,
            player_projections=player_projections,
        )

        if persist_ledger:
            self._append_to_prediction_ledger(pred_obj)

        return pred_obj

    def _project_players(
        self,
        ctx: _MatchupContext,
        stage2_df: pl.DataFrame,
        goalie_feat_df: pl.DataFrame,
    ) -> PlayerMatchupProjections | None:
        """Stage 2 skater and goalie projections conditioned on the Stage 1 matchup forecast."""
        if self.stage2_model is None or not self.stage2_model.is_fitted:
            raise RuntimeError(
                "Stage 2 player projections requested (--include-players), "
                "but no Stage 2 model is present in the bundle. "
                "Run 'sports-ml train --sport hockey --include-stage2'."
            )
        if stage2_df.is_empty():
            return None

        skater_preds, home_skaters, away_skaters = self._project_skaters(
            self.stage2_model, ctx, stage2_df
        )
        if not goalie_feat_df.is_empty():
            goalies_pred = self._project_goalies(
                self.stage2_model, ctx, goalie_feat_df, skater_preds
            )
        else:
            goalies_pred = pl.DataFrame()

        return PlayerMatchupProjections(
            home_skaters=home_skaters,
            away_skaters=away_skaters,
            goalies=goalies_pred,
        )

    def _project_skaters(
        self,
        stage2_model: Stage2PlayerProjectionModel,
        ctx: _MatchupContext,
        stage2_df: pl.DataFrame,
    ) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
        home_code, away_code = ctx.home_code, ctx.away_code
        matchup_skaters = stage2_df.filter(
            (pl.col("game_id") == ctx.game_id_val) & pl.col("team").is_in([home_code, away_code])
        )
        if matchup_skaters.is_empty():
            # Use each team's active current-season roster skaters conditioned on Stage 1
            home_latest = select_active_team_skaters(
                self.settings,
                stage2_df,
                home_code,
                away_code,
                True,
                ctx.game_id_val,
                ctx.game_date,
                offline=ctx.offline,
            )
            away_latest = select_active_team_skaters(
                self.settings,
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
            self.metadata,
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
        self,
        stage2_model: Stage2PlayerProjectionModel,
        ctx: _MatchupContext,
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
                self.settings,
                starters,
                home_code,
                away_code,
                True,
                ctx.game_id_val,
                ctx.game_date,
                offline=ctx.offline,
            )
            away_g = select_active_team_starting_goalie(
                self.settings,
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
            self.settings,
            goalies_pred,
            [home_code, away_code],
            offline=ctx.offline,
        )

    def predict_date(
        self,
        game_date: date,
        *,
        include_players: bool = False,
        matchup_filter: str | None = None,
        offline: bool = False,
        persist_ledger: bool = True,
    ) -> list[MatchupPrediction]:
        """Predict all scheduled matchups on `game_date` (or a specific `AWAY@HOME` filter)."""
        if matchup_filter:
            cleaned = matchup_filter.upper().replace(" ", "")
            if "@" in cleaned:
                away_part, home_part = cleaned.split("@", maxsplit=1)
            elif "VS" in cleaned:
                home_part, away_part = cleaned.split("VS", maxsplit=1)
            else:
                raise ValueError(
                    f"Invalid --matchup format '{matchup_filter}'. Expected 'AWAY@HOME'."
                )
            return [
                self.predict_matchup(
                    home_team=home_part,
                    away_team=away_part,
                    game_date=game_date,
                    include_players=include_players,
                    offline=offline,
                    persist_ledger=persist_ledger,
                )
            ]

        games_path = self.settings.paths.silver_dir / "hockey" / "games.parquet"
        if not games_path.exists():
            raise FileNotFoundError(
                f"Silver games table not found at '{games_path}'. Run 'sports-ml ingest' first."
            )

        games_df = pl.read_parquet(games_path)
        slate_df = games_df.filter(pl.col("game_date") == game_date)
        if slate_df.is_empty():
            slate_df = games_df.tail(1)

        gold_bundle = build_and_persist_gold_features(self.settings)
        results: list[MatchupPrediction] = []
        for row in slate_df.iter_rows(named=True):
            results.append(
                self.predict_matchup(
                    home_team=str(row["home_team"]),
                    away_team=str(row["away_team"]),
                    game_date=row["game_date"],
                    include_players=include_players,
                    offline=offline,
                    persist_ledger=persist_ledger,
                    _gold_bundle=gold_bundle,
                )
            )
        return results

    def predict_team_next_games(
        self,
        team: str,
        n_games: int = 1,
        *,
        from_date: date | None = None,
        include_players: bool = False,
        offline: bool = False,
        persist_ledger: bool = True,
    ) -> list[MatchupPrediction]:
        """Predict the next `n_games` scheduled matchups for `team` in chronological order."""
        if n_games < 1:
            raise ValueError(f"n_games must be >= 1, got {n_games}.")

        team_code = normalize_tricode(team)
        games_path = self.settings.paths.silver_dir / "hockey" / "games.parquet"
        if not games_path.exists():
            raise FileNotFoundError(
                f"Silver games table not found at '{games_path}'. Run 'sports-ml ingest' first."
            )

        games_df = pl.read_parquet(games_path).sort(["game_date", "start_time_utc", "game_id"])
        team_games_df = games_df.filter(
            (pl.col("home_team") == team_code) | (pl.col("away_team") == team_code)
        )
        if team_games_df.is_empty():
            raise ValueError(f"No scheduled games found in Silver table for team '{team_code}'.")

        if from_date is not None:
            on_or_after = team_games_df.filter(pl.col("game_date") >= from_date)
            if on_or_after.is_empty():
                raise ValueError(
                    f"No scheduled games found for team '{team_code}' on or after "
                    f"{from_date.isoformat()}."
                )
            target_df = on_or_after.head(n_games)
        else:
            today_utc = datetime.now(tz=UTC).date()
            fut_games = team_games_df.filter(pl.col("game_state") != "FINAL")
            fut_upcoming = fut_games.filter(pl.col("game_date") >= today_utc)
            if not fut_upcoming.is_empty():
                target_df = fut_upcoming.head(n_games)
            elif not fut_games.is_empty():
                target_df = fut_games.head(n_games)
            else:
                target_df = team_games_df.tail(n_games)

        gold_bundle = build_and_persist_gold_features(self.settings)
        results: list[MatchupPrediction] = []
        for row in target_df.iter_rows(named=True):
            results.append(
                self.predict_matchup(
                    home_team=str(row["home_team"]),
                    away_team=str(row["away_team"]),
                    game_date=row["game_date"],
                    include_players=include_players,
                    offline=offline,
                    persist_ledger=persist_ledger,
                    _gold_bundle=gold_bundle,
                )
            )
        return results
