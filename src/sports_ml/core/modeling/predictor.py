"""Shared two-stage matchup predictor template (`core/modeling/predictor.py`).

Sports subclass `BaseMatchupPredictor` (bundle loading, settings and the fingerprint check done by
`ModelRegistry.load_bundle`) and, for schedule-driven sports, `ScheduleMatchupPredictor` (slate and
"next N games for a team" selection). Sports keep ownership of feature-row construction, target
semantics (binary vs. 1X2), confidence-warning content and ledger columns.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, ClassVar, Generic, TypeVar

import polars as pl

from sports_ml.config import Settings, get_settings
from sports_ml.core.data.concurrency import (
    ConcurrencyLimits,
    ExecutionBudget,
    make_budget,
    use_budget,
)
from sports_ml.core.modeling.context import PredictionContext, silver_parquet_inputs
from sports_ml.core.modeling.ledger import (
    MatchupOutcome,
    replay_ledger_writes,
    run_matchups,
)
from sports_ml.core.modeling.ledger import append_ledger_row as append_ledger_row
from sports_ml.core.modeling.registry import ModelMetadata, ModelRegistry

S1 = TypeVar("S1")
S2 = TypeVar("S2")
P = TypeVar("P")
Predictor = TypeVar("Predictor", bound="BaseMatchupPredictor[Any, Any]")


@contextmanager
def matchup_concurrency(predictor: Any, limits: ConcurrencyLimits) -> Iterator[None]:
    """Run the block with opt-in matchup concurrency on `predictor` (sequential by default).

    Also installs the ambient budget so live lookups deep in the predictor take provider slots.
    """
    budget = make_budget(limits)
    if budget is not None:
        predictor.budget = budget
    try:
        with use_budget(budget):
            yield
    finally:
        if budget is not None:
            predictor.budget = None


class BaseMatchupPredictor(Generic[S1, S2]):
    """Holds a loaded Stage 1 (and optional Stage 2) model with its metadata and settings."""

    def __init__(
        self,
        *,
        metadata: ModelMetadata,
        stage1_model: S1,
        stage2_model: S2 | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.metadata = metadata
        self.stage1_model = stage1_model
        self.stage2_model = stage2_model
        self.settings = settings or get_settings()
        self._prediction_context: PredictionContext[Any] = PredictionContext(
            self._build_prediction_inputs, self._prediction_input_paths
        )
        # Opt-in bounded concurrency for matchups within one call; `None` is sequential.
        self.budget: ExecutionBudget | None = None

    def _build_prediction_inputs(self) -> Any:
        """Build the run-scoped inputs shared by every matchup (Gold frames, Silver tables)."""
        raise NotImplementedError

    def _prediction_input_paths(self) -> Iterable[Path]:
        """Files the shared inputs derive from; a change to any of them forces a rebuild."""
        raise NotImplementedError

    @property
    def matchup_workers(self) -> int:
        return self.budget.matchup_workers if self.budget is not None else 1

    def ordered_matchups(self, outcomes: list[MatchupOutcome[P]]) -> list[P]:
        """Replay each task's ledger writes in order and raise the first failure, if any.

        Reproduces the sequential loop: rows written before a failing matchup are kept, and
        nothing after it is written.
        """
        results: list[P] = []
        for outcome in outcomes:
            replay_ledger_writes(outcome.writes)
            if outcome.error is not None:
                raise outcome.error
            results.append(outcome.value)  # type: ignore[arg-type]
        return results

    def prediction_inputs(self) -> Any:
        """Shared read-only inputs, built on first use and reused until their files change."""
        return self._prediction_context.get()

    @classmethod
    def from_artifacts(
        cls: type[Predictor],
        artifact_dir: str | Path,
        *,
        settings: Settings | None = None,
        **init_kwargs: Any,
    ) -> Predictor:
        """Load a fingerprinted model bundle from `artifact_dir` (schema/git checks included)."""
        bundle = ModelRegistry.load_bundle(artifact_dir)
        resolved_settings = settings or get_settings(root_dir=bundle.bundle_dir.parents[2])
        return cls(
            metadata=bundle.metadata,
            stage1_model=bundle.stage1_model,
            stage2_model=bundle.stage2_model,
            settings=resolved_settings,
            **init_kwargs,
        )


def split_matchup_filter(raw: str) -> tuple[str, str]:
    """Parse `AWAY@HOME` or `HOME VS AWAY` (case/space-insensitive) into `(away, home)`."""
    cleaned = raw.upper().replace(" ", "")
    if "@" in cleaned:
        away, home = cleaned.split("@", maxsplit=1)
    elif "VS" in cleaned:
        home, away = cleaned.split("VS", maxsplit=1)
    else:
        raise ValueError(f"Invalid --matchup format '{raw}'. Expected 'AWAY@HOME'.")
    return away, home


def split_away_home(raw: str, *, example: str) -> tuple[str, str]:
    """Split a strict `AWAY@HOME` string into raw `(away, home)` parts (not normalized)."""
    if "@" not in raw:
        raise ValueError(f"Invalid matchup format '{raw}'. Expected 'AWAY@HOME' ({example}).")
    away, home = raw.split("@", maxsplit=1)
    return away, home


def coalesce_right_columns(joined: pl.DataFrame, columns: tuple[str, ...]) -> pl.DataFrame:
    """After a join, fill each `col` from its `col_right` twin and drop the twin."""
    for col in columns:
        right_col = f"{col}_right"
        if right_col in joined.columns:
            joined = joined.with_columns(
                pl.coalesce([pl.col(col), pl.col(right_col)]).alias(col)
            ).drop(right_col)
    return joined


@dataclass(frozen=True)
class ScheduleSpec:
    """Where and how a sport's Silver schedule table is read."""

    sport: str
    table: str
    noun: str
    date_col: str
    sort_cols: tuple[str, ...]
    ingest_hint: str


def read_silver_schedule(spec: ScheduleSpec, settings: Settings) -> pl.DataFrame:
    """Read the Silver schedule table, raising `FileNotFoundError` with an ingest hint."""
    path = settings.paths.silver_dir / spec.sport / spec.table
    if not path.exists():
        raise FileNotFoundError(
            f"Silver {spec.noun} table not found at '{path}'. {spec.ingest_hint}"
        )
    return pl.read_parquet(path)


def scheduled_start_time(
    games: pl.DataFrame,
    *,
    home_team: str,
    away_team: str,
    day: date,
    date_col: str,
    league: str | None = None,
    event_seq: int | None = None,
) -> datetime | None:
    """Read kickoff only from a uniquely matched schedule row, never a synthesized feature."""
    if not {date_col, "home_team", "away_team", "start_time_utc"}.issubset(games.columns):
        return None
    match = (
        (pl.col(date_col) == day)
        & (pl.col("home_team") == home_team)
        & (pl.col("away_team") == away_team)
    )
    if league is not None:
        if "league" not in games.columns:
            return None
        match &= pl.col("league").str.to_uppercase() == league.upper()
    if event_seq is not None:
        if "event_seq" not in games.columns:
            return None
        match &= pl.col("event_seq") == event_seq
    rows = games.filter(match)
    if rows.height != 1:
        return None
    value = rows["start_time_utc"][0]
    if isinstance(value, datetime) and value.utcoffset() is not None:
        return value.astimezone(UTC)
    return None


def select_next_team_games(
    team_games: pl.DataFrame,
    *,
    spec: ScheduleSpec,
    team_code: str,
    n_games: int,
    from_date: date | None,
) -> pl.DataFrame:
    """Rows of `team_games` (chronological) to predict: on/after `from_date`, else upcoming.

    Without `from_date`: the first `n_games` upcoming non-FINAL games (on/after today in UTC), else
    the first non-FINAL games, else the latest `n_games`.
    """
    if team_games.is_empty():
        raise ValueError(f"No scheduled {spec.noun} found in Silver table for team '{team_code}'.")

    if from_date is not None:
        on_or_after = team_games.filter(pl.col(spec.date_col) >= from_date)
        if on_or_after.is_empty():
            raise ValueError(
                f"No scheduled {spec.noun} found for team '{team_code}' on or after "
                f"{from_date.isoformat()}."
            )
        return on_or_after.head(n_games)

    today_utc = datetime.now(tz=UTC).date()
    pending = team_games.filter(pl.col("game_state") != "FINAL")
    upcoming = pending.filter(pl.col(spec.date_col) >= today_utc)
    if not upcoming.is_empty():
        return upcoming.head(n_games)
    if not pending.is_empty():
        return pending.head(n_games)
    return team_games.tail(n_games)


class ScheduleMatchupPredictor(BaseMatchupPredictor[S1, S2], Generic[S1, S2, P]):
    """Template for sports predicting from a Silver schedule (`predict_date` / team next games).

    Subclasses set `schedule`, implement the three hooks, and expose their public
    `predict_date` / `predict_team_next_games` signatures as thin wrappers over `_predict_slate`
    and `_predict_team_next`.
    """

    schedule: ClassVar[ScheduleSpec]

    def _scheduled_start_time(self, home_team: str, away_team: str, day: date) -> datetime | None:
        path = self.settings.paths.silver_dir / self.schedule.sport / self.schedule.table
        if not path.exists():
            return None
        return scheduled_start_time(
            pl.read_parquet(path),
            home_team=home_team,
            away_team=away_team,
            day=day,
            date_col=self.schedule.date_col,
        )

    def _normalize_team(self, team: str) -> str:
        raise NotImplementedError

    def _build_gold_bundle(self) -> Any:
        raise NotImplementedError

    def _gold_input_paths(self) -> Iterable[Path]:
        """Files the Gold bundle derives from; defaults to the sport's Silver Parquet tables."""
        return silver_parquet_inputs(self.settings.paths.silver_dir / self.schedule.sport)

    def _build_prediction_inputs(self) -> Any:
        return self._build_gold_bundle()

    def _prediction_input_paths(self) -> Iterable[Path]:
        return self._gold_input_paths()

    def _predict_one(
        self,
        *,
        home_team: str,
        away_team: str,
        day: date,
        include_players: bool,
        offline: bool,
        persist_ledger: bool,
        gold_bundle: Any | None,
    ) -> P:
        raise NotImplementedError

    def _predict_rows(
        self,
        rows: pl.DataFrame,
        *,
        include_players: bool,
        offline: bool,
        persist_ledger: bool,
    ) -> list[P]:
        gold_bundle = self.prediction_inputs()
        if self.matchup_workers > 1 and rows.height > 1:
            outcomes = run_matchups(
                lambda row: self._predict_one(
                    home_team=str(row["home_team"]),
                    away_team=str(row["away_team"]),
                    day=row[self.schedule.date_col],
                    include_players=include_players,
                    offline=offline,
                    persist_ledger=persist_ledger,
                    gold_bundle=gold_bundle,
                ),
                list(rows.iter_rows(named=True)),
                workers=self.matchup_workers,
                budget=self.budget,
            )
            return self.ordered_matchups(outcomes)
        return [
            self._predict_one(
                home_team=str(row["home_team"]),
                away_team=str(row["away_team"]),
                day=row[self.schedule.date_col],
                include_players=include_players,
                offline=offline,
                persist_ledger=persist_ledger,
                gold_bundle=gold_bundle,
            )
            for row in rows.iter_rows(named=True)
        ]

    def _predict_slate(
        self,
        day: date,
        *,
        include_players: bool,
        matchup_filter: str | None,
        offline: bool,
        persist_ledger: bool,
    ) -> list[P]:
        if matchup_filter:
            away, home = split_matchup_filter(matchup_filter)
            return [
                self._predict_one(
                    home_team=home,
                    away_team=away,
                    day=day,
                    include_players=include_players,
                    offline=offline,
                    persist_ledger=persist_ledger,
                    gold_bundle=None,
                )
            ]

        games_df = read_silver_schedule(self.schedule, self.settings)
        slate_df = games_df.filter(pl.col(self.schedule.date_col) == day)
        if slate_df.is_empty():
            slate_df = games_df.tail(1)
        return self._predict_rows(
            slate_df,
            include_players=include_players,
            offline=offline,
            persist_ledger=persist_ledger,
        )

    def _predict_team_next(
        self,
        team: str,
        n_games: int,
        *,
        from_date: date | None,
        include_players: bool,
        offline: bool,
        persist_ledger: bool,
    ) -> list[P]:
        if n_games < 1:
            raise ValueError(f"n_games must be >= 1, got {n_games}.")

        team_code = self._normalize_team(team)
        games_df = read_silver_schedule(self.schedule, self.settings).sort(
            list(self.schedule.sort_cols)
        )
        team_games = games_df.filter(
            (pl.col("home_team") == team_code) | (pl.col("away_team") == team_code)
        )
        target_df = select_next_team_games(
            team_games,
            spec=self.schedule,
            team_code=team_code,
            n_games=n_games,
            from_date=from_date,
        )
        return self._predict_rows(
            target_df,
            include_players=include_players,
            offline=offline,
            persist_ledger=persist_ledger,
        )
