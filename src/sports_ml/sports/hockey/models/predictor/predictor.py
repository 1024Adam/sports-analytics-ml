"""Unified two-stage NHL matchup predictor service (`models/predictor/predictor.py`).

Exposes `HockeyMatchupPredictor.predict_matchup(..., include_players=...)` and
`predict_date(...)`, surfaces pre-prediction confidence warnings (starting goalie
confirmation status, data freshness, MoneyPuck fallback, and Bayesian shrinkage
flags), appends to `data/predictions/hockey_predictions.parquet`, and scores the
live prediction ledger against completed Silver games.
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import date
from pathlib import Path

import polars as pl

from sports_ml.config import Settings
from sports_ml.core.data.concurrency import LoadOnceCache
from sports_ml.core.data.locks import file_lock
from sports_ml.core.data.tables import write_gold_tables, write_parquet_atomic
from sports_ml.core.modeling.context import input_signature
from sports_ml.core.modeling.predictor import ScheduleMatchupPredictor, ScheduleSpec
from sports_ml.core.modeling.registry import ModelMetadata, ModelRegistry
from sports_ml.sports.hockey.constants import normalize_tricode
from sports_ml.sports.hockey.features.goalie import build_goalie_rolling_features
from sports_ml.sports.hockey.features.player import build_stage2_player_features
from sports_ml.sports.hockey.features.team import (
    build_stage1_game_features,
    build_team_rolling_features,
)
from sports_ml.sports.hockey.models.prediction_types import (
    MatchupPrediction,
    PlayerMatchupProjections,
)
from sports_ml.sports.hockey.models.predictor.inputs import (
    append_to_prediction_ledger,
    collect_confidence_warnings,
    resolve_matchup_goalie_statuses,
    resolve_matchup_market_odds,
    score_prediction_ledger,
    synthesize_matchup_row_if_missing,
)
from sports_ml.sports.hockey.models.predictor.players import MatchupContext, project_players
from sports_ml.sports.hockey.models.stage1_game import Stage1GameOutcomeModel
from sports_ml.sports.hockey.models.stage2_player import Stage2PlayerProjectionModel

__all__ = [
    "HockeyMatchupPredictor",
    "MatchupPrediction",
    "PlayerMatchupProjections",
    "build_and_persist_gold_features",
    "score_prediction_ledger",
]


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
        team_rolling_features=team_feat_df,
        goalie_rolling_features=goalie_feat_df if not goalie_feat_df.is_empty() else None,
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

    gold_tables = {"stage1_game_features.parquet": stage1_df}
    if not stage2_df.is_empty():
        gold_tables["stage2_player_features.parquet"] = stage2_df
    write_gold_tables(gold_dir, gold_tables)

    return stage1_df, stage2_df, team_feat_df, goalie_feat_df


_PREDICTION_BUNDLE_VERSION = 1
_PREDICTION_BUNDLE_FRAMES = (
    ("stage1.parquet", 0),
    ("stage2.parquet", 1),
    ("team.parquet", 2),
    ("goalie.parquet", 3),
)


def _prediction_bundle_dir(settings: Settings) -> Path:
    return settings.paths.gold_dir / "hockey" / ".prediction-bundle"


def _silver_signature(settings: Settings) -> dict[str, str]:
    silver_dir = settings.paths.silver_dir / "hockey"
    return {
        str(path): sha
        for path, _mtime, _size, sha in input_signature(silver_dir.glob("*.parquet"))
        if sha is not None
    }


def _write_manifest(path: Path, payload: dict[str, object]) -> None:
    fd, tmp_name = tempfile.mkstemp(prefix=".manifest.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as output:
            json.dump(payload, output, sort_keys=True, separators=(",", ":"))
            output.flush()
            os.fsync(output.fileno())
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _load_prediction_bundle(
    settings: Settings,
    metadata: ModelMetadata,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame] | None:
    bundle_dir = _prediction_bundle_dir(settings)
    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.exists():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("version") != _PREDICTION_BUNDLE_VERSION:
            return None
        if manifest.get("silver") != _silver_signature(settings):
            return None
        if manifest.get("stage1_schema_sha256") != metadata.schema_sha256:
            return None
        if manifest.get("stage2_schema_sha256") != metadata.stage2_schema_sha256:
            return None
        if manifest.get("stage1_model_sha256") != metadata.stage1_model_sha256:
            return None
        if manifest.get("stage2_model_sha256") != metadata.stage2_model_sha256:
            return None
        frames = tuple(
            pl.read_parquet(bundle_dir / frame_name)
            for frame_name, _position in _PREDICTION_BUNDLE_FRAMES
        )
        if frames[0].is_empty():
            return None
        stage1, stage2, team, goalie = frames
        return stage1, stage2, team, goalie
    except (OSError, ValueError, json.JSONDecodeError, pl.exceptions.ComputeError):
        return None


def _publish_prediction_bundle(
    settings: Settings,
    metadata: ModelMetadata,
    bundle: tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame],
    *,
    silver_before: dict[str, str],
) -> None:
    silver_after = _silver_signature(settings)
    if silver_before != silver_after:
        return
    bundle_dir = _prediction_bundle_dir(settings)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    with file_lock(bundle_dir):
        # Recheck after acquiring the cache lock so an older builder cannot publish first.
        if silver_before != _silver_signature(settings):
            return
        for (frame_name, _position), frame in zip(_PREDICTION_BUNDLE_FRAMES, bundle, strict=True):
            write_parquet_atomic(frame, bundle_dir / frame_name)
        _write_manifest(
            bundle_dir / "manifest.json",
            {
                "version": _PREDICTION_BUNDLE_VERSION,
                "silver": silver_after,
                "stage1_schema_sha256": metadata.schema_sha256,
                "stage2_schema_sha256": metadata.stage2_schema_sha256,
                "stage1_model_sha256": metadata.stage1_model_sha256,
                "stage2_model_sha256": metadata.stage2_model_sha256,
            },
        )


class HockeyMatchupPredictor(
    ScheduleMatchupPredictor[Stage1GameOutcomeModel, Stage2PlayerProjectionModel, MatchupPrediction]
):
    """Unified two-stage inference service for NHL matchups."""

    schedule = ScheduleSpec(
        sport="hockey",
        table="games.parquet",
        noun="games",
        date_col="game_date",
        sort_cols=("game_date", "start_time_utc", "game_id"),
        ingest_hint="Run 'sports-ml ingest' first.",
    )

    def __init__(
        self,
        *,
        metadata: ModelMetadata,
        stage1_model: Stage1GameOutcomeModel,
        stage2_model: Stage2PlayerProjectionModel | None = None,
        settings: Settings | None = None,
    ) -> None:
        super().__init__(
            metadata=metadata,
            stage1_model=stage1_model,
            stage2_model=stage2_model,
            settings=settings,
        )
        self._live_odds_cache: LoadOnceCache[date, pl.DataFrame] = LoadOnceCache()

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
            _gold_bundle if _gold_bundle is not None else self.prediction_inputs()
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
            ctx = MatchupContext(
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
        ctx: MatchupContext,
        stage2_df: pl.DataFrame,
        goalie_feat_df: pl.DataFrame,
    ) -> PlayerMatchupProjections | None:
        return project_players(
            self.settings, self.metadata, self.stage2_model, ctx, stage2_df, goalie_feat_df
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
        return self._predict_slate(
            game_date,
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
    ) -> list[MatchupPrediction]:
        """Predict the next `n_games` scheduled matchups for `team` in chronological order."""
        return self._predict_team_next(
            team,
            n_games,
            from_date=from_date,
            include_players=include_players,
            offline=offline,
            persist_ledger=persist_ledger,
        )

    def _normalize_team(self, team: str) -> str:
        return normalize_tricode(team)

    def _build_gold_bundle(
        self,
    ) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
        cached = _load_prediction_bundle(self.settings, self.metadata)
        if cached is not None:
            return cached
        silver_before = _silver_signature(self.settings)
        bundle = build_and_persist_gold_features(self.settings)
        _publish_prediction_bundle(
            self.settings,
            self.metadata,
            bundle,
            silver_before=silver_before,
        )
        return bundle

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
    ) -> MatchupPrediction:
        return self.predict_matchup(
            home_team=home_team,
            away_team=away_team,
            game_date=day,
            include_players=include_players,
            offline=offline,
            persist_ledger=persist_ledger,
            _gold_bundle=gold_bundle,
        )
