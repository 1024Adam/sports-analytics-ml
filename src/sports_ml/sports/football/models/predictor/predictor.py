"""Unified two-stage NFL matchup predictor (`football/models/predictor/predictor.py`).

`FootballMatchupPredictor` exposes `predict_matchup(season, week, away, home, ...)`,
`predict_week`, `predict_date`, and `predict_team_next_games`. Stage 1 gives calibrated
`P(Home)` / `P(Away)` plus expected scores; the optional Stage 2 layer projects QB / RB / WR / TE
stat lines reconciled to the Stage 1 team totals. Pre-game confidence warnings
(`CONFIRMED_QB`, `PROBABLE_QB`, `QB_UNCERTAIN`, `BACKUP_QB`, `EARLY_SEASON_SHRINKAGE`,
`DEBUT_OR_NEW_QB_PRIOR`, `NEUTRAL_OR_INTERNATIONAL_SITE`, `KEY_OFFENSIVE_PLAYER_OUT`,
`STAGE1_ONLY_NO_PLAYER_DATA`) are surfaced, and every prediction is appended to
`data/predictions/football_predictions.parquet` (player lines to
`data/predictions/football_player_predictions.parquet`) for later live scoring.

Predictions made for games that are already FINAL are retrospective: Stage 2 rows then use the
team's recent contributors (never the realized participants), but ratings and rolling state are
whatever the Gold builder recorded strictly pre-game.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl

from sports_ml.config import Settings
from sports_ml.core.modeling.predictor import BaseMatchupPredictor, split_away_home
from sports_ml.core.modeling.registry import ModelMetadata, ModelRegistry
from sports_ml.sports.football.constants import normalize_football_team
from sports_ml.sports.football.features.pipeline import build_football_stage1_features
from sports_ml.sports.football.ingestion.lineups import ResolvedStartingQB
from sports_ml.sports.football.models.predictor.ledger import (
    PLAYER_LEDGER_NAME,
    TEAM_LEDGER_NAME,
    FootballLedgerScore,
    append_prediction_ledger,
    load_football_scored_games,
    score_football_prediction_ledger,
)
from sports_ml.sports.football.models.predictor.qb import (
    CONFIRMED_SOURCES as CONFIRMED_SOURCES,
)
from sports_ml.sports.football.models.predictor.qb import (
    PROBABLE_QB_MIN_P as PROBABLE_QB_MIN_P,
)
from sports_ml.sports.football.models.predictor.qb import qb_card, resolve_starters
from sports_ml.sports.football.models.predictor.silver import SilverBundle, load_silver
from sports_ml.sports.football.models.predictor.stage2 import (
    EARLY_SEASON_GAMES as EARLY_SEASON_GAMES,
)
from sports_ml.sports.football.models.predictor.stage2 import (
    KEY_CARRY_SHARE as KEY_CARRY_SHARE,
)
from sports_ml.sports.football.models.predictor.stage2 import (
    KEY_PASS_SHARE as KEY_PASS_SHARE,
)
from sports_ml.sports.football.models.predictor.stage2 import (
    KEY_TARGET_SHARE as KEY_TARGET_SHARE,
)
from sports_ml.sports.football.models.predictor.stage2 import (
    OUT_P_ACTIVE as OUT_P_ACTIVE,
)
from sports_ml.sports.football.models.predictor.stage2 import build_warnings, stage2_projection
from sports_ml.sports.football.models.predictor.types import (
    FootballMatchupPrediction,
    FootballPlayerMatchupProjections,
    FootballQBCard,
)
from sports_ml.sports.football.models.stage1 import Stage1FootballGameModel
from sports_ml.sports.football.models.stage2_player import Stage2FootballPlayerModel


def _utc_now() -> datetime:
    return datetime.now(tz=UTC)


class FootballMatchupPredictor(
    BaseMatchupPredictor[Stage1FootballGameModel, Stage2FootballPlayerModel]
):
    """Two-stage inference service for NFL matchups."""

    def __init__(
        self,
        *,
        metadata: ModelMetadata,
        stage1_model: Stage1FootballGameModel,
        stage2_model: Stage2FootballPlayerModel | None = None,
        settings: Settings | None = None,
        as_of_time_utc: datetime | None = None,
    ) -> None:
        super().__init__(
            metadata=metadata,
            stage1_model=stage1_model,
            stage2_model=stage2_model,
            settings=settings,
        )
        self.as_of_time_utc = as_of_time_utc
        self._silver: SilverBundle | None = None
        self._gold: pl.DataFrame | None = None
        self._resolved: dict[tuple[int, str], ResolvedStartingQB] = {}

    @classmethod
    def from_artifacts(  # type: ignore[override]  # narrows the base's `**init_kwargs`
        cls,
        artifact_dir: str | Path,
        *,
        settings: Settings | None = None,
        as_of_time_utc: datetime | None = None,
    ) -> FootballMatchupPredictor:
        """Load a fingerprinted football bundle from `artifact_dir`."""
        return super().from_artifacts(
            artifact_dir, settings=settings, as_of_time_utc=as_of_time_utc
        )

    # ------------------------------------------------------------------ data

    def _load_silver(self) -> SilverBundle:
        if self._silver is None:
            self._silver = load_silver(self.settings)
        return self._silver

    def gold_features(self) -> pl.DataFrame:
        """Stage 1 Gold matrix rebuilt from Silver (with resolver starters for upcoming games)."""
        if self._gold is not None:
            return self._gold
        silver = self._load_silver()
        self._gold = build_football_stage1_features(
            silver.games,
            silver.team_logs,
            silver.qb_logs,
            player_logs=silver.player_logs,
            availability=silver.availability,
            draft_picks=silver.draft_picks,
            starting_qbs=resolve_starters(
                silver, self._resolved, self.as_of_time_utc or _utc_now()
            ),
            snap_logs=silver.snap_logs,
            weather=silver.weather,
            as_of_time_utc=self.as_of_time_utc,
            micro_logs=silver.micro_logs,
        )
        ModelRegistry.validate_features(self._gold, self.metadata, stage=1)
        return self._gold

    # --------------------------------------------------------------- prediction

    def predict_games(
        self,
        game_ids: Iterable[int],
        *,
        include_players: bool = False,
        persist_ledger: bool = True,
    ) -> list[FootballMatchupPrediction]:
        """Predict the listed Silver `game_id`s (Stage 1 and optional Stage 2)."""
        ids = sorted({int(g) for g in game_ids})
        if not ids:
            return []
        silver = self._load_silver()
        gold = self.gold_features()
        target = gold.filter(pl.col("game_id").is_in(ids))
        if target.is_empty():
            return []
        preds = self.stage1_model.predict(target)

        proj: pl.DataFrame | None = None
        key_out: set[tuple[int, str]] = set()
        if include_players:
            proj, key_out = stage2_projection(
                self.stage2_model,
                silver,
                self._resolved,
                gold=gold,
                preds=preds,
                game_ids=ids,
                as_of_time_utc=self.as_of_time_utc,
            )

        market_by_game = {
            int(r["game_id"]): r
            for r in silver.games.select(
                "game_id",
                *[
                    c
                    for c in ("market_spread_home", "market_total_points", "market_prob_home")
                    if c in silver.games.columns
                ],
            ).iter_rows(named=True)
        }
        game_dates = {
            int(r["game_id"]): r["game_date"]
            for r in silver.games.select("game_id", "game_date").iter_rows(named=True)
        }
        merged = target.join(
            preds.select(
                "game_id",
                "home_win_prob",
                "away_win_prob",
                "expected_home_score",
                "expected_away_score",
                "expected_margin",
                "expected_total",
            ),
            on="game_id",
        ).sort("start_time_utc", "event_seq", "game_id")

        results: list[FootballMatchupPrediction] = []
        for row in merged.iter_rows(named=True):
            gid = int(row["game_id"])
            home, away = str(row["home_team"]), str(row["away_team"])
            cards = (
                qb_card(row, "home", silver, self._resolved),
                qb_card(row, "away", silver, self._resolved),
            )
            players: FootballPlayerMatchupProjections | None = None
            if proj is not None:
                game_proj = proj.filter(pl.col("game_id") == gid)
                players = FootballPlayerMatchupProjections(
                    home=game_proj.filter(pl.col("team") == home),
                    away=game_proj.filter(pl.col("team") == away),
                )
            has_rows = players is not None and (not players.home.is_empty())
            warnings = build_warnings(
                row,
                cards,
                include_players=include_players,
                player_rows_available=has_rows,
                key_player_out=bool({(gid, home), (gid, away)} & key_out),
            )
            results.append(
                FootballMatchupPrediction(
                    game_id=gid,
                    season=int(row["season"]),
                    week=int(row["week"]),
                    season_type=str(row["season_type"]),
                    game_date=game_dates[gid],
                    start_time_utc=row["start_time_utc"],
                    game_state=str(row["game_state"]),
                    home_team=home,
                    away_team=away,
                    home_win_prob=float(row["home_win_prob"]),
                    away_win_prob=float(row["away_win_prob"]),
                    expected_home_score=float(row["expected_home_score"]),
                    expected_away_score=float(row["expected_away_score"]),
                    expected_margin=float(row["expected_margin"]),
                    expected_total=float(row["expected_total"]),
                    home_qb=cards[0],
                    away_qb=cards[1],
                    warnings=warnings,
                    player_projections=players,
                    market_spread_home=market_by_game.get(gid, {}).get("market_spread_home"),
                    market_total_points=market_by_game.get(gid, {}).get("market_total_points"),
                    market_prob_home=market_by_game.get(gid, {}).get("market_prob_home"),
                )
            )
        if persist_ledger:
            self._append_to_prediction_ledger(results)
        return results

    def _append_to_prediction_ledger(self, predictions: list[FootballMatchupPrediction]) -> None:
        append_prediction_ledger(self.settings, self.metadata, predictions, _utc_now())

    # ------------------------------------------------------------- entry points

    def _select_games(self, predicate: pl.Expr) -> pl.DataFrame:
        return (
            self._load_silver()
            .games.filter(predicate)
            .sort("start_time_utc", "event_seq", "game_id")
        )

    def upcoming_week(self) -> tuple[int, int] | None:
        """Return `(season, week)` of the earliest not-yet-final scheduled game, if any."""
        pending = self._select_games(pl.col("game_state") != "FINAL")
        if pending.is_empty():
            return None
        return int(pending["season"][0]), int(pending["week"][0])

    def predict_matchup(
        self,
        season: int,
        week: int,
        away_team: str,
        home_team: str,
        *,
        include_players: bool = False,
        persist_ledger: bool = True,
    ) -> FootballMatchupPrediction:
        """Predict one `AWAY@HOME` game in `(season, week)`."""
        away, home = normalize_football_team(away_team), normalize_football_team(home_team)
        games = self._select_games(
            (pl.col("season") == season)
            & (pl.col("week") == week)
            & (pl.col("home_team") == home)
            & (pl.col("away_team") == away)
        )
        if games.is_empty():
            raise ValueError(f"No scheduled game {away}@{home} in season {season} week {week}.")
        return self.predict_games(
            [int(games["game_id"][0])],
            include_players=include_players,
            persist_ledger=persist_ledger,
        )[0]

    def predict_week(
        self,
        season: int,
        week: int,
        *,
        include_players: bool = False,
        persist_ledger: bool = True,
        matchup_filter: str | None = None,
    ) -> list[FootballMatchupPrediction]:
        """Predict every game in `(season, week)` (optionally a single `AWAY@HOME`)."""
        if matchup_filter:
            away, home = parse_matchup(matchup_filter)
            return [
                self.predict_matchup(
                    season,
                    week,
                    away,
                    home,
                    include_players=include_players,
                    persist_ledger=persist_ledger,
                )
            ]
        games = self._select_games((pl.col("season") == season) & (pl.col("week") == week))
        return self.predict_games(
            games["game_id"].to_list(),
            include_players=include_players,
            persist_ledger=persist_ledger,
        )

    def predict_date(
        self,
        game_date: date,
        *,
        include_players: bool = False,
        matchup_filter: str | None = None,
        persist_ledger: bool = True,
    ) -> list[FootballMatchupPrediction]:
        """Predict every game on `game_date` (optionally a single `AWAY@HOME`)."""
        games = self._select_games(pl.col("game_date") == game_date)
        if matchup_filter:
            away, home = parse_matchup(matchup_filter)
            games = games.filter((pl.col("home_team") == home) & (pl.col("away_team") == away))
        return self.predict_games(
            games["game_id"].to_list(),
            include_players=include_players,
            persist_ledger=persist_ledger,
        )

    def predict_team_next_games(
        self,
        team: str,
        n_games: int = 1,
        *,
        from_date: date | None = None,
        include_players: bool = False,
        persist_ledger: bool = True,
    ) -> list[FootballMatchupPrediction]:
        """Predict the next `n_games` scheduled games (or most recent, if none upcoming)."""
        norm = normalize_football_team(team)
        mine = self._select_games((pl.col("home_team") == norm) | (pl.col("away_team") == norm))
        if mine.is_empty():
            raise ValueError(f"No Silver football games found for team '{team}'.")
        if from_date is not None:
            chosen = mine.filter(pl.col("game_date") >= from_date)
        else:
            upcoming = mine.filter(pl.col("game_state") != "FINAL")
            chosen = upcoming if not upcoming.is_empty() else mine.tail(max(1, n_games))
        ids = chosen.head(max(1, n_games))["game_id"].to_list()
        return self.predict_games(
            ids, include_players=include_players, persist_ledger=persist_ledger
        )


def parse_matchup(raw: str) -> tuple[str, str]:
    """Parse `AWAY@HOME` into normalized `(away, home)` team codes."""
    away, home = split_away_home(raw, example="e.g., KC@BUF")
    return normalize_football_team(away.strip()), normalize_football_team(home.strip())


__all__ = [
    "PLAYER_LEDGER_NAME",
    "TEAM_LEDGER_NAME",
    "FootballLedgerScore",
    "load_football_scored_games",
    "FootballMatchupPrediction",
    "FootballMatchupPredictor",
    "FootballPlayerMatchupProjections",
    "FootballQBCard",
    "parse_matchup",
    "score_football_prediction_ledger",
]
