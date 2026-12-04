"""Watchlist: a personal cross-sport list of watched teams and its prediction orchestrator.

Entries are keyed by `(sport, league, team)` so tricodes that collide across sports (`PHI`,
`BOS`, `LAC`, ...) coexist. This module is sport-agnostic: team validation and normalization are
supplied by per-sport `TeamResolver` implementations registered through `register_team_resolver`
(see `sports_ml/sports/watchlist.py`), and prediction is delegated to per-sport
`WatchlistSportAdapter` callables that wrap each plugin's existing `predict_team_next_games`. It
adds no modeling and changes no prediction output.

The list lives in `config/watchlist.toml` (git-ignored). The path honors
`SPORTS_ML_WATCHLIST_FILE`, then `SPORTS_ML_ROOT_DIR`. A missing file is an empty list, and
saves are atomic (write to a sibling temp file, then `os.replace`).
"""

from __future__ import annotations

import os
import tempfile
import time
import tomllib
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict

from sports_ml.config import get_settings
from sports_ml.core.data.concurrency import ExecutionBudget, map_ordered, use_budget
from sports_ml.core.modeling.ledger import replay_ledger_writes, run_matchups

WATCHLIST_FILE_ENV = "SPORTS_ML_WATCHLIST_FILE"
DEFAULT_RELATIVE_PATH = Path("config") / "watchlist.toml"


class WatchlistConfigError(ValueError):
    """Invalid sport/team/league, or a malformed watchlist file."""


class ResolvedTeam(BaseModel):
    """A team after sport-specific validation/normalization."""

    model_config = ConfigDict(frozen=True)

    sport: str
    league: str
    team: str
    full_name: str


class TeamResolver(Protocol):
    """Per-sport team validation. Implementations raise `WatchlistConfigError` for unknown teams."""

    def resolve(self, team: str, league: str | None) -> ResolvedTeam: ...


_RESOLVERS: dict[str, TeamResolver] = {}


def register_team_resolver(sport: str, resolver: TeamResolver) -> None:
    """Register (or replace) the `TeamResolver` for `sport`."""
    _RESOLVERS[sport.strip().lower()] = resolver


def registered_sports() -> tuple[str, ...]:
    """Sports that currently have a registered resolver."""
    return tuple(sorted(_RESOLVERS))


def resolve_team(sport: str, team: str, league: str | None = None) -> ResolvedTeam:
    """Resolve `(sport, team[, league])` through the registered resolver."""
    key = sport.strip().lower()
    resolver = _RESOLVERS.get(key)
    if resolver is None:
        supported = ", ".join(registered_sports()) or "none"
        raise WatchlistConfigError(f"Unknown sport '{sport}'. Supported sports: {supported}.")
    if not team.strip():
        raise WatchlistConfigError("Team code cannot be empty.")
    return resolver.resolve(team, league.strip().lower() if league else None)


class WatchedTeam(BaseModel):
    """One watched team, keyed by `(sport, league, team)`."""

    model_config = ConfigDict(frozen=True)

    sport: str
    league: str
    team: str
    label: str | None = None

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.sport, self.league, self.team)


def watchlist_path(root_dir: Path | None = None) -> Path:
    """Resolve the watchlist file: env override, else `<root>/config/watchlist.toml`."""
    override = os.environ.get(WATCHLIST_FILE_ENV)
    if override:
        return Path(override).expanduser().resolve()
    root = root_dir if root_dir is not None else get_settings().paths.root_dir
    return root / DEFAULT_RELATIVE_PATH


def _toml_string(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


class WatchlistConfig(BaseModel):
    """Ordered, de-duplicated watched teams with load/save/add/remove/list."""

    model_config = ConfigDict(frozen=True)

    teams: tuple[WatchedTeam, ...] = ()

    def list(self) -> tuple[WatchedTeam, ...]:
        return self.teams

    def add(
        self,
        sport: str,
        team: str,
        league: str | None = None,
        label: str | None = None,
    ) -> tuple[WatchlistConfig, WatchedTeam, bool]:
        """Return `(new_config, entry, added)`; re-adding an existing key is a no-op."""
        resolved = resolve_team(sport, team, league)
        entry = WatchedTeam(
            sport=resolved.sport, league=resolved.league, team=resolved.team, label=label
        )
        existing = next((t for t in self.teams if t.key == entry.key), None)
        if existing is not None:
            return self, existing, False
        return WatchlistConfig(teams=(*self.teams, entry)), entry, True

    def remove(
        self, sport: str, team: str, league: str | None = None
    ) -> tuple[WatchlistConfig, tuple[WatchedTeam, ...]]:
        """Return `(new_config, removed_entries)`; `league=None` matches any league."""
        resolved = resolve_team(sport, team, league)
        match_league = league is not None
        removed = tuple(
            t
            for t in self.teams
            if t.sport == resolved.sport
            and t.team == resolved.team
            and (not match_league or t.league == resolved.league)
        )
        keep = tuple(t for t in self.teams if t not in removed)
        return WatchlistConfig(teams=keep), removed

    @classmethod
    def load(cls, path: Path) -> WatchlistConfig:
        """Load and validate `path`; a missing file is an empty list."""
        if not path.exists():
            return cls()
        try:
            raw = tomllib.loads(path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as exc:
            raise WatchlistConfigError(f"Invalid TOML in '{path}': {exc}") from exc
        if "starred" in raw:
            raise WatchlistConfigError(
                f"{path}: found a legacy [[starred]] table; the watchlist now uses [[watched]] "
                f"(file config/watchlist.toml, env {WATCHLIST_FILE_ENV}). "
                "Rename the table and file."
            )
        rows = raw.get("watched", [])
        if not isinstance(rows, list):
            raise WatchlistConfigError(f"'watched' in '{path}' must be an array of tables.")
        config = cls()
        for i, row in enumerate(rows, start=1):
            if not isinstance(row, dict) or "sport" not in row or "team" not in row:
                raise WatchlistConfigError(
                    f"Entry #{i} in '{path}' needs at least `sport` and `team`."
                )
            label = row.get("label")
            config, _, _ = config.add(
                str(row["sport"]),
                str(row["team"]),
                str(row["league"]) if row.get("league") else None,
                str(label) if label else None,
            )
        return config

    def to_toml(self) -> str:
        blocks = []
        for t in self.teams:
            lines = [
                "[[watched]]",
                f"sport = {_toml_string(t.sport)}",
                f"league = {_toml_string(t.league)}",
                f"team = {_toml_string(t.team)}",
            ]
            if t.label:
                lines.append(f"label = {_toml_string(t.label)}")
            blocks.append("\n".join(lines))
        header = "# Managed by `sports-ml watchlist`; safe to edit by hand.\n"
        return header + ("\n\n".join(blocks) + "\n" if blocks else "")

    def save(self, path: Path) -> None:
        """Atomically write the list to `path` (the old file survives any failure)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(self.to_toml())
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise


# ----------------------------------------------------------------------------- orchestration


class WatchedSkipReason(StrEnum):
    """Why a watched team produced no prediction."""

    NO_UPCOMING_GAME = "NO_UPCOMING_GAME"
    NO_TRAINED_ARTIFACTS = "NO_TRAINED_ARTIFACTS"
    SOURCE_UNAVAILABLE = "SOURCE_UNAVAILABLE"


class ArtifactsMissingError(RuntimeError):
    """Raised by an adapter's `load_predictor` when no trained bundle exists."""


@dataclass(frozen=True)
class GameSlot:
    """Where a prediction sits in time: UTC kickoff and whether the game is already final."""

    kickoff_utc: datetime
    is_final: bool = False


@dataclass(frozen=True)
class ScheduledEvent:
    """One schedule row (any sport) with the identity fields needed to match ledger rows."""

    sport: str
    league: str
    home_team: str
    away_team: str
    game_date: date | None
    kickoff_utc: datetime | None
    state: str
    event_id: int | None = None
    event_seq: int = 1

    @property
    def has_real_id(self) -> bool:
        return self.event_id is not None and self.event_id >= 0

    @property
    def identity(self) -> tuple[Any, ...]:
        """Stable key: the event ID when real, else date/teams (always with league and sequence)."""
        if self.has_real_id:
            return (self.sport, self.league, self.event_id, self.event_seq)
        return (
            self.sport,
            self.league,
            self.game_date,
            self.home_team,
            self.away_team,
            self.event_seq,
        )


@dataclass(frozen=True)
class LedgerSpec:
    """Column names a sport's prediction ledger uses to identify an event."""

    id_key: str
    date_key: str
    seq_key: str | None = None
    league_key: str | None = None
    home_key: str = "home_team"
    away_key: str = "away_team"
    time_key: str = "predicted_at_utc"


@dataclass(frozen=True)
class WatchlistSportAdapter:
    """Per-sport hooks over an existing plugin predictor (no new modeling).

    `sync` runs at most once per sport per run, `load_predictor` once per sport, and `predict`
    once per watched team (it must call the plugin's `predict_team_next_games`).
    """

    sport: str
    sync: Callable[[], None]
    load_predictor: Callable[[], Any]
    predict: Callable[[Any, WatchedTeam, int], Sequence[Any]]
    locate: Callable[[Any], GameSlot]
    # Cheap check run before `sync` so a missing model skips the sport without downloading data.
    preflight: Callable[[], None] | None = None
    # `--today` hooks (all optional so next-N adapters keep working unchanged).
    # `list_events` reads the schedule without touching any predictor; `predict_event` predicts
    # exactly one event WITHOUT writing the ledger; `persist` writes that prediction afterwards.
    list_events: Callable[[], Sequence[ScheduledEvent]] | None = None
    predict_event: Callable[[Any, ScheduledEvent], Any] | None = None
    persist: Callable[[Any, Any], None] | None = None
    load_ledger: Callable[[], list[dict[str, Any]]] | None = None
    ledger_spec: LedgerSpec | None = None
    saved_players: Callable[[ScheduledEvent, dict[str, Any]], Any] | None = None
    # Cheap schedule check (`team`, `n_games`): False when the next-games selection could only
    # contain finished games, so the team is reported as NO_UPCOMING_GAME without building
    # features, predicting, or writing a post-game "prediction" to the ledger.
    has_upcoming: Callable[[WatchedTeam, int], bool] | None = None
    # False when the sport's predictor cannot safely serve concurrent calls; it then always runs
    # sequentially, even under an opt-in matchup budget.
    parallel_safe: bool = True
    # Cheap live schedule read for `--today` (`teams`, window start/end UTC): the sport's events
    # for the window straight from its schedule feed. It bypasses cache freshness (it may refresh
    # a raw cache file) and writes nothing to Silver. `None` (the hook or its result) means the
    # feed cannot cover every watched league reliably; it raises on a feed failure. Never set
    # offline.
    discover_slate: (
        Callable[[Sequence[WatchedTeam], datetime, datetime], Sequence[ScheduledEvent] | None]
        | None
    ) = None


@dataclass(frozen=True)
class WatchedPrediction:
    entry: WatchedTeam
    prediction: Any
    kickoff_utc: datetime


@dataclass(frozen=True)
class WatchedSkip:
    entry: WatchedTeam
    reason: WatchedSkipReason
    detail: str = ""


@dataclass
class WatchlistRunResult:
    predictions: list[WatchedPrediction] = field(default_factory=list)
    skips: list[WatchedSkip] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def succeeded(self) -> bool:
        return bool(self.predictions)

    def by_sport(self) -> dict[str, list[WatchedPrediction]]:
        """Predictions per sport (chronological), sports ordered by their first kickoff."""
        groups: dict[str, list[WatchedPrediction]] = {}
        for p in self.predictions:
            groups.setdefault(p.entry.sport, []).append(p)
        return dict(sorted(groups.items(), key=lambda kv: kv[1][0].kickoff_utc))


def _as_utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


@dataclass
class _TeamOutcome:
    predictions: list[Any]
    seconds: float
    error: Exception | None = None


def _may_have_upcoming(adapter: WatchlistSportAdapter, entry: WatchedTeam, n_games: int) -> bool:
    """True unless the adapter can prove the team has no unplayed game (errors mean "maybe")."""
    if adapter.has_upcoming is None:
        return True
    try:
        return adapter.has_upcoming(entry, n_games)
    except Exception:
        return True


def _predict_teams(
    adapter: WatchlistSportAdapter,
    predictor: Any,
    teams: Sequence[WatchedTeam],
    n_games: int,
    budget: ExecutionBudget | None,
    say: Callable[[str], None],
) -> Iterator[tuple[WatchedTeam, _TeamOutcome]]:
    """Yield each team's outcome in team order, computing concurrently when opted in.

    A team that fails keeps the ledger rows its call wrote before failing (as in the sequential
    loop); a failure while writing a captured row counts as that team's failure.
    """

    def run(entry: WatchedTeam) -> tuple[list[Any], float]:
        started = time.perf_counter()
        return list(adapter.predict(predictor, entry, n_games)), time.perf_counter() - started

    pending = [t for t in teams if _may_have_upcoming(adapter, t, n_games)]
    workers = budget.matchup_workers if budget is not None else 1
    if workers <= 1 or len(pending) <= 1 or not adapter.parallel_safe:
        for entry in teams:
            if entry not in pending:
                yield entry, _TeamOutcome([], 0.0)
                continue
            say(f"{adapter.sport}: predicting {entry.team}...")
            started = time.perf_counter()
            try:
                predictions = list(adapter.predict(predictor, entry, n_games))
            except Exception as exc:
                yield entry, _TeamOutcome([], time.perf_counter() - started, exc)
            else:
                yield entry, _TeamOutcome(predictions, time.perf_counter() - started)
        return

    with use_budget(budget):
        outcomes = run_matchups(run, pending, workers=workers, budget=budget, stop_on_error=False)
    by_team = dict(zip((t.key for t in pending), outcomes, strict=True))
    for entry in teams:
        outcome = by_team.get(entry.key)
        if outcome is None:
            yield entry, _TeamOutcome([], 0.0)
            continue
        say(f"{adapter.sport}: predicting {entry.team}...")
        error = outcome.error
        try:
            replay_ledger_writes(outcome.writes)
        except Exception as exc:
            error = error or exc
        if error is not None:
            yield entry, _TeamOutcome([], 0.0, error)
        else:
            predictions, seconds = outcome.value  # type: ignore[misc]
            yield entry, _TeamOutcome(predictions, seconds)


def _run_sport(
    sport: str,
    teams: list[WatchedTeam],
    adapter: WatchlistSportAdapter | None,
    n_games: int,
    budget: ExecutionBudget | None,
    say: Callable[[str], None],
) -> WatchlistRunResult:
    """Preflight, sync, load and predict one sport's teams; never raises for expected failures."""
    result = WatchlistRunResult()
    if adapter is None:
        result.skips.extend(
            WatchedSkip(t, WatchedSkipReason.SOURCE_UNAVAILABLE, f"no adapter for '{sport}'")
            for t in teams
        )
        return result
    if adapter.preflight is not None:
        try:
            adapter.preflight()
        except (ArtifactsMissingError, FileNotFoundError) as exc:
            say(f"{sport}: skipped (NO_TRAINED_ARTIFACTS)")
            result.skips.extend(
                WatchedSkip(t, WatchedSkipReason.NO_TRAINED_ARTIFACTS, str(exc)) for t in teams
            )
            return result
    say(f"{sport}: syncing live data...")
    started = time.perf_counter()
    try:
        adapter.sync()
    except Exception as exc:
        result.warnings.append(f"{sport}: live sync failed ({exc}); using cached data.")
        say(f"{sport}: live sync failed; using cached data")
    else:
        say(f"{sport}: sync done in {time.perf_counter() - started:.0f}s")
    try:
        predictor = adapter.load_predictor()
    except (ArtifactsMissingError, FileNotFoundError) as exc:
        say(f"{sport}: skipped (NO_TRAINED_ARTIFACTS)")
        result.skips.extend(
            WatchedSkip(t, WatchedSkipReason.NO_TRAINED_ARTIFACTS, str(exc)) for t in teams
        )
        return result
    except Exception as exc:
        say(f"{sport}: skipped (SOURCE_UNAVAILABLE)")
        result.skips.extend(
            WatchedSkip(t, WatchedSkipReason.SOURCE_UNAVAILABLE, str(exc)) for t in teams
        )
        return result

    for entry, outcome in _predict_teams(adapter, predictor, teams, n_games, budget, say):
        if outcome.error is not None:
            say(f"{sport} {entry.team}: skipped (SOURCE_UNAVAILABLE)")
            result.skips.append(
                WatchedSkip(entry, WatchedSkipReason.SOURCE_UNAVAILABLE, str(outcome.error))
            )
            continue
        upcoming = []
        for pred in outcome.predictions:
            slot = adapter.locate(pred)
            if not slot.is_final:
                upcoming.append(WatchedPrediction(entry, pred, _as_utc(slot.kickoff_utc)))
        if not upcoming:
            say(f"{sport} {entry.team}: skipped (NO_UPCOMING_GAME)")
            result.skips.append(
                WatchedSkip(entry, WatchedSkipReason.NO_UPCOMING_GAME, "no scheduled game")
            )
            continue
        result.predictions.extend(upcoming)
        say(f"{sport} {entry.team}: predicted in {outcome.seconds:.0f}s")
    return result


def run_watchlist_predictions(
    entries: Iterable[WatchedTeam],
    adapters: Mapping[str, WatchlistSportAdapter],
    *,
    n_games: int = 1,
    on_event: Callable[[str], None] | None = None,
    budget: ExecutionBudget | None = None,
) -> WatchlistRunResult:
    """Predict each watched team's next `n_games`, never aborting on a per-team failure.

    Entries are grouped by sport: each sport is synced once and gets one predictor. A sync error
    is recorded as a warning and the cached Silver tables are used. Per-team failures become
    `WatchedSkip` rows; finished games are not "upcoming" and are dropped. Predictions are
    returned sorted by kickoff time. `on_event` receives a progress line as each step starts or
    finishes (sync, predictor load, per-team result).

    With an opt-in `budget` a sport's teams are predicted concurrently (matchup workers > 1) and
    sports run at the same time (sport workers > 1; each sport's sync, predictor load and
    predictions stay in order). Each team's work runs with its ledger writes captured; they are
    replayed in team order, and per-sport results are merged in the original sport order, so
    ledger rows, results, skips and their order match the sequential run.
    """

    def say(message: str) -> None:
        if on_event is not None:
            on_event(message)

    by_sport: dict[str, list[WatchedTeam]] = {}
    for entry in entries:
        by_sport.setdefault(entry.sport, []).append(entry)

    def run_sport(item: tuple[str, list[WatchedTeam]]) -> WatchlistRunResult:
        sport, teams = item
        slot = budget.sport_slot() if budget is not None else nullcontext()
        with slot, use_budget(budget):
            return _run_sport(sport, teams, adapters.get(sport), n_games, budget, say)

    workers = budget.limits.sport_workers if budget is not None else 1
    result = WatchlistRunResult()
    for outcome in map_ordered(run_sport, list(by_sport.items()), workers=workers):
        if outcome.error is not None:
            raise outcome.error  # `_run_sport` isolates every expected failure itself
        part = outcome.value
        assert part is not None
        result.predictions.extend(part.predictions)
        result.skips.extend(part.skips)
        result.warnings.extend(part.warnings)

    result.predictions.sort(key=lambda p: (p.kickoff_utc, p.entry.sport, p.entry.team))
    return result


__all__ = [
    "ArtifactsMissingError",
    "GameSlot",
    "LedgerSpec",
    "ResolvedTeam",
    "ScheduledEvent",
    "TeamResolver",
    "WatchedPrediction",
    "WatchedSkip",
    "WatchedSkipReason",
    "WatchedTeam",
    "WatchlistConfig",
    "WatchlistConfigError",
    "WatchlistRunResult",
    "WatchlistSportAdapter",
    "register_team_resolver",
    "registered_sports",
    "resolve_team",
    "watchlist_path",
]
