"""Unified two-stage MLB & NPB Baseball matchup predictor (`models/predictor/predictor.py`).

Exposes `BaseballMatchupPredictor` supporting `predict_matchup(...)`, `predict_date(...)`,
and `predict_team_next_games(...)` across MLB (`2-way`) and NPB (`3-way 12-inning + DNB`),
surfaces pre-game confidence warnings (`CONFIRMED_SP` vs `PROBABLE_SP` vs
`ROTATION_PROJECTED_SP`, `CONFIRMED_LINEUP_1_9` vs `PLATOON_PROJECTED_LINEUP`,
`CROSS_LEAGUE_TRANSLATION_PRIOR`, `NPB_NEUTRAL_PROVINCIAL_STADIUM`, `STATCAST_FALLBACK`),
appends to `data/predictions/baseball_predictions.parquet`, and scores the live ledger.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, NamedTuple

import polars as pl

from sports_ml.core.modeling.context import silver_parquet_inputs
from sports_ml.core.modeling.ledger import run_matchups
from sports_ml.core.modeling.predictor import (
    BaseMatchupPredictor,
    append_ledger_row,
    scheduled_start_time,
    split_away_home,
)
from sports_ml.core.modeling.registry import ModelRegistry
from sports_ml.sports.baseball.constants import (
    BaseballLeague,
    normalize_baseball_team,
    resolve_team_league,
)
from sports_ml.sports.baseball.models.gold_features import (
    build_and_persist_baseball_gold_features,
)
from sports_ml.sports.baseball.models.ledger_scoring import (
    load_baseball_scored_games,
    score_baseball_prediction_ledger,
)
from sports_ml.sports.baseball.models.matchup_row import synthesize_matchup_row_if_missing
from sports_ml.sports.baseball.models.prediction_types import (
    BaseballMatchupPrediction,
    BaseballPlayerMatchupProjections,
)
from sports_ml.sports.baseball.models.predictor.assembly import (
    assemble_prediction,
    prediction_warnings,
    resolve_pregame_lineups,
)
from sports_ml.sports.baseball.models.predictor.players import build_player_projections
from sports_ml.sports.baseball.models.stage1.game import Stage1BaseballGameModel
from sports_ml.sports.baseball.models.stage2.player import Stage2BaseballPlayerModel

__all__ = [
    "BaseballMatchupPrediction",
    "BaseballMatchupPredictor",
    "BaseballPlayerMatchupProjections",
    "build_and_persist_baseball_gold_features",
    "load_baseball_scored_games",
    "score_baseball_prediction_ledger",
]


def _read_silver_table(silver_dir: Path, name: str) -> pl.DataFrame:
    path = silver_dir / name
    return pl.read_parquet(path) if path.exists() else pl.DataFrame()


class BaseballPredictionInputs(NamedTuple):
    """Gold frames plus the Silver tables read for pregame lineup resolution."""

    stage1_df: pl.DataFrame
    stage2_bat_df: pl.DataFrame
    stage2_pit_df: pl.DataFrame
    games_df: pl.DataFrame
    pitcher_logs_df: pl.DataFrame
    batter_logs_df: pl.DataFrame


class BaseballMatchupPredictor(
    BaseMatchupPredictor[Stage1BaseballGameModel, Stage2BaseballPlayerModel]
):
    """Unified two-stage inference service for MLB & NPB baseball matchups."""

    def _build_prediction_inputs(self) -> BaseballPredictionInputs:
        stage1_df, stage2_bat_df, stage2_pit_df = build_and_persist_baseball_gold_features(
            self.settings, league="all"
        )
        silver_dir = self.settings.paths.silver_dir / "baseball"
        return BaseballPredictionInputs(
            stage1_df,
            stage2_bat_df,
            stage2_pit_df,
            _read_silver_table(silver_dir, "games.parquet"),
            _read_silver_table(silver_dir, "pitcher_game_logs.parquet"),
            _read_silver_table(silver_dir, "batter_game_logs.parquet"),
        )

    def _prediction_input_paths(self) -> Iterable[Path]:
        return silver_parquet_inputs(self.settings.paths.silver_dir / "baseball")

    def _synthesize_matchup_row_if_missing(
        self,
        stage1_df: pl.DataFrame,
        home_code: str,
        away_code: str,
        game_date: date,
        league: BaseballLeague,
        event_seq: int = 1,
    ) -> pl.DataFrame:
        return synthesize_matchup_row_if_missing(
            stage1_df, home_code, away_code, game_date, league, event_seq
        )

    def _append_to_prediction_ledger(self, pred: BaseballMatchupPrediction) -> None:
        pred_dir = self.settings.paths.predictions_dir
        pred_dir.mkdir(parents=True, exist_ok=True)
        ledger_path = pred_dir / "baseball_predictions.parquet"

        new_row = pl.DataFrame(
            {
                "predicted_at_utc": [datetime.now(tz=UTC)],
                "game_id": [int(pred.game_id) if pred.game_id is not None else -1],
                "event_seq": [int(pred.event_seq)],
                "league": [pred.league],
                "game_date": [pred.game_date],
                "home_team": [pred.home_team],
                "away_team": [pred.away_team],
                "model_version": [self.metadata.model_version],
                "home_win_prob": [pred.home_win_prob],
                "draw_prob": [pred.draw_prob],
                "away_win_prob": [pred.away_win_prob],
                "home_dnb_prob": [pred.home_dnb_prob],
                "away_dnb_prob": [pred.away_dnb_prob],
                "expected_home_runs": [pred.expected_home_runs],
                "expected_away_runs": [pred.expected_away_runs],
                "home_starter_status": [pred.home_starter_status],
                "away_starter_status": [pred.away_starter_status],
                "home_lineup_status": [pred.home_lineup_status],
                "away_lineup_status": [pred.away_lineup_status],
            }
        )

        append_ledger_row(ledger_path, new_row, how="diagonal")

    def predict_matchup(
        self,
        home_team: str,
        away_team: str,
        game_date: date,
        *,
        league: str | None = None,
        event_seq: int = 1,
        include_players: bool = False,
        offline: bool = False,
        persist_ledger: bool = True,
    ) -> BaseballMatchupPrediction:
        """Predict a single MLB or NPB matchup (Stage 1 + optional Stage 2 player projections)."""
        _ = offline
        home_code = normalize_baseball_team(home_team)
        away_code = normalize_baseball_team(away_team)
        resolved_lg: BaseballLeague = (
            "NPB"
            if (league and league.strip().upper() == "NPB")
            or resolve_team_league(home_code) == "NPB"
            else "MLB"
        )

        inputs: BaseballPredictionInputs = self.prediction_inputs()
        stage1_df, stage2_bat_df, stage2_pit_df = (
            inputs.stage1_df,
            inputs.stage2_bat_df,
            inputs.stage2_pit_df,
        )
        games_df = inputs.games_df
        pitcher_logs_df = inputs.pitcher_logs_df
        batter_logs_df = inputs.batter_logs_df

        match_row_df = self._synthesize_matchup_row_if_missing(
            stage1_df,
            home_code,
            away_code,
            game_date,
            resolved_lg,
            event_seq=event_seq,
        )

        ModelRegistry.validate_features(
            match_row_df,
            self.metadata,
            stage=1,
            enforce_column_order=False,
        )
        s1_pred_df = self.stage1_model.predict(match_row_df)
        p_row = s1_pred_df.row(0, named=True)

        gid = int(p_row["game_id"]) if p_row.get("game_id") is not None else None
        cutoff_utc = datetime(game_date.year, game_date.month, game_date.day, 23, 59, tzinfo=UTC)

        home_resolved, away_resolved = resolve_pregame_lineups(
            p_row,
            home_code,
            away_code,
            pitcher_logs_df=pitcher_logs_df,
            batter_logs_df=batter_logs_df,
            games_df=games_df,
            cutoff_utc=cutoff_utc,
        )
        warnings = prediction_warnings(p_row, home_code, away_code, home_resolved, away_resolved)

        latest_date_str = (
            str(games_df.filter(pl.col("game_state") == "FINAL")["game_date"].max())[:10]
            if not games_df.is_empty() and "game_state" in games_df.columns
            else None
        )

        player_proj: BaseballPlayerMatchupProjections | None = None
        if include_players:
            player_proj = build_player_projections(
                self.stage2_model,
                p_row,
                stage2_bat_df,
                stage2_pit_df,
                home_code=home_code,
                away_code=away_code,
                home_resolved=home_resolved,
                away_resolved=away_resolved,
                gid=gid,
                event_seq=event_seq,
            )

        prediction = assemble_prediction(
            p_row,
            gid=gid,
            event_seq=event_seq,
            resolved_lg=resolved_lg,
            game_date=game_date,
            start_time_utc=scheduled_start_time(
                games_df,
                home_team=home_code,
                away_team=away_code,
                day=game_date,
                date_col="game_date",
                league=resolved_lg,
                event_seq=event_seq,
            ),
            home_code=home_code,
            away_code=away_code,
            home_resolved=home_resolved,
            away_resolved=away_resolved,
            latest_date_str=latest_date_str,
            warnings=warnings,
            player_proj=player_proj,
        )

        if persist_ledger:
            self._append_to_prediction_ledger(prediction)
        return prediction

    def predict_date(
        self,
        game_date: date,
        *,
        league: str = "all",
        include_players: bool = False,
        matchup_filter: str | None = None,
        event_seq: int | None = None,
        offline: bool = False,
        persist_ledger: bool = True,
    ) -> list[BaseballMatchupPrediction]:
        """Predict all scheduled MLB and/or NPB games on `game_date` (or a specific `AWAY@HOME`)."""
        if matchup_filter:
            away_raw, home_raw = split_away_home(matchup_filter, example="e.g., SDP@LAD or YOM@HAN")
            return [
                self.predict_matchup(
                    home_team=home_raw,
                    away_team=away_raw,
                    game_date=game_date,
                    league=league if league.lower() != "all" else None,
                    event_seq=event_seq or 1,
                    include_players=include_players,
                    offline=offline,
                    persist_ledger=persist_ledger,
                )
            ]

        silver_games_path = self.settings.paths.silver_dir / "baseball" / "games.parquet"
        if not silver_games_path.exists():
            return []

        games_df = pl.read_parquet(silver_games_path).filter(pl.col("game_date") == game_date)
        lg_up = league.strip().upper()
        if lg_up in {"MLB", "NPB"}:
            games_df = games_df.filter(pl.col("league") == lg_up)
        if event_seq is not None:
            games_df = games_df.filter(pl.col("event_seq") == int(event_seq))

        return self._predict_games(
            games_df.sort(["start_time_utc", "event_seq", "game_id"]),
            include_players=include_players,
            offline=offline,
            persist_ledger=persist_ledger,
        )

    def _predict_games(
        self,
        games: pl.DataFrame,
        *,
        include_players: bool,
        offline: bool,
        persist_ledger: bool,
        game_date: date | None = None,
    ) -> list[BaseballMatchupPrediction]:
        """Predict each Silver game row in order; matchups may run concurrently (opt-in)."""

        def predict(r: dict[str, Any]) -> BaseballMatchupPrediction:
            return self.predict_matchup(
                home_team=str(r["home_team"]),
                away_team=str(r["away_team"]),
                game_date=game_date or r["game_date"],
                league=str(r["league"]),
                event_seq=int(r.get("event_seq") or 1),
                include_players=include_players,
                offline=offline,
                persist_ledger=persist_ledger,
            )

        rows = list(games.iter_rows(named=True))
        if self.matchup_workers > 1 and len(rows) > 1:
            self.prediction_inputs()  # one shared build before the workers start
            return self.ordered_matchups(
                run_matchups(predict, rows, workers=self.matchup_workers, budget=self.budget)
            )
        return [predict(r) for r in rows]

    def predict_team_next_games(
        self,
        team: str,
        n_games: int = 1,
        *,
        from_date: date | None = None,
        include_players: bool = False,
        offline: bool = False,
        persist_ledger: bool = True,
    ) -> list[BaseballMatchupPrediction]:
        """Predict the next `n_games` scheduled games for an MLB or NPB club."""
        norm_team = normalize_baseball_team(team)
        silver_games_path = self.settings.paths.silver_dir / "baseball" / "games.parquet"
        if not silver_games_path.exists():
            raise ValueError(
                "No Silver baseball games found. Run 'sports-ml ingest --sport baseball'."
            )

        games_df = pl.read_parquet(silver_games_path)
        team_games = games_df.filter(
            (pl.col("home_team") == norm_team) | (pl.col("away_team") == norm_team)
        ).sort(["game_date", "start_time_utc", "event_seq", "game_id"])

        if from_date is not None:
            upcoming = team_games.filter(pl.col("game_date") >= from_date)
        else:
            fut = team_games.filter(pl.col("game_state") == "FUT")
            upcoming = fut if not fut.is_empty() else team_games.tail(n_games)

        return self._predict_games(
            upcoming.head(max(1, n_games)),
            include_players=include_players,
            offline=offline,
            persist_ledger=persist_ledger,
        )
