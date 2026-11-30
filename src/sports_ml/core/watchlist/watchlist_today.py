"""`predict --watched --today`: the full local-day slate of watched games, started or not.

Sport-agnostic orchestration over `WatchlistSportAdapter` hooks. The invariants:

* the schedule is enumerated *before* any predictor runs, so nothing unrelated is predicted or
  written to a ledger;
* "today" is the machine's local calendar day, applied to the actual UTC kickoff;
* a game whose kickoff has passed (or that is final, postponed, cancelled or ambiguous) is never
  predicted; its latest *verifiable* pregame ledger row is shown instead, or an explicit
  "no verified pregame prediction";
* kickoff and state are re-read right before inference and again right before persistence, so a
  game that starts mid-run is never recorded as a pregame prediction.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta, tzinfo
from datetime import time as dtime
from enum import StrEnum
from typing import Any

from sports_ml.core.data.concurrency import ExecutionBudget, use_budget
from sports_ml.core.modeling.ledger import run_matchups
from sports_ml.core.watchlist.watchlist import (
    ArtifactsMissingError,
    LedgerSpec,
    ScheduledEvent,
    WatchedSkipReason,
    WatchedTeam,
    WatchlistSportAdapter,
)


class EventStatus(StrEnum):
    UPCOMING = "UPCOMING"
    STARTED = "STARTED"
    FINAL = "FINAL"
    POSTPONED = "POSTPONED"
    CANCELLED = "CANCELLED"
    UNKNOWN = "UNKNOWN"
    UNRELIABLE_KICKOFF = "UNRELIABLE_KICKOFF"


_FINAL_STATES = frozenset({"FINAL", "OFF", "F", "FT", "COMPLETED", "COMPLETE"})
_POSTPONED_STATES = frozenset({"POSTPONED", "PPD", "POSTPONE", "DELAYED_POSTPONED"})
_CANCELLED_STATES = frozenset({"CANCELLED", "CANCELED", "CANC", "ABANDONED"})
_LIVE_STATES = frozenset({"LIVE", "IN_PROGRESS", "INPROGRESS", "CRIT", "PROGRESS"})
_FUTURE_STATES = frozenset({"FUT", "PRE", "SCHEDULED", "NS", "PREVIEW", "PREGAME"})

# Skip reasons that count as failures for the exit code (a missing kickoff is only reported).
FAILURE_REASONS = frozenset(
    {WatchedSkipReason.NO_TRAINED_ARTIFACTS, WatchedSkipReason.SOURCE_UNAVAILABLE}
)


def as_utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def local_day_bounds(now: datetime, tz: tzinfo | None = None) -> tuple[date, datetime, datetime]:
    """Return `(local_date, start_utc, end_utc)` of the local calendar day containing `now`.

    `tz=None` means the machine's local timezone. Midnights are converted with the zone's own
    rules, so a 23- or 25-hour DST day yields a correctly sized half-open `[start, end)` window.
    """
    local_now = now.astimezone(tz) if tz is not None else now.astimezone()
    day = local_now.date()

    def midnight(d: date) -> datetime:
        naive = datetime.combine(d, dtime.min)
        aware = naive.replace(tzinfo=tz) if tz is not None else naive.astimezone()
        return aware.astimezone(UTC)

    return day, midnight(day), midnight(day + timedelta(days=1))


def classify_event(event: ScheduledEvent, now: datetime) -> EventStatus:
    """Status from the actual kickoff and the source state; never from `game_date` alone."""
    state = event.state.strip().upper()
    if state in _POSTPONED_STATES:
        return EventStatus.POSTPONED
    if state in _CANCELLED_STATES:
        return EventStatus.CANCELLED
    if state in _FINAL_STATES:
        return EventStatus.FINAL
    if event.kickoff_utc is None:
        return EventStatus.UNRELIABLE_KICKOFF
    started = as_utc(event.kickoff_utc) <= as_utc(now)
    if state in _LIVE_STATES:
        return EventStatus.STARTED if started else EventStatus.UNKNOWN
    if state in _FUTURE_STATES:
        return EventStatus.STARTED if started else EventStatus.UPCOMING
    return EventStatus.UNKNOWN


@dataclass(frozen=True)
class SavedPick:
    """Outcome of looking for the latest verifiable pregame ledger row."""

    row: dict[str, Any] | None
    reason: str = ""

    @property
    def verified(self) -> bool:
        return self.row is not None


def _is_real_id(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def select_pregame_row(
    rows: Iterable[Mapping[str, Any]],
    event: ScheduledEvent,
    spec: LedgerSpec,
    *,
    identity_is_unique: bool = True,
) -> SavedPick:
    """Latest ledger row for `event` recorded strictly before its kickoff, or why none verifies.

    Rows match on a real event ID (plus event sequence/league when the ledger records them).
    Placeholder IDs (`-1`/null) are never treated as IDs: such rows only match through an
    unambiguous league/date/teams/sequence key, and only when the schedule has exactly one
    event with that key.
    """
    if event.kickoff_utc is None:
        return SavedPick(None, "kickoff time is unknown, so a row cannot be shown as pregame")
    kickoff = as_utc(event.kickoff_utc)

    def same_scope(row: Mapping[str, Any]) -> bool:
        if spec.seq_key is not None and int(row.get(spec.seq_key) or 1) != event.event_seq:
            return False
        if spec.league_key is not None:
            league = str(row.get(spec.league_key) or "").lower()
            if league and league != event.league.lower():
                return False
        return True

    by_id: list[Mapping[str, Any]] = []
    by_key: list[Mapping[str, Any]] = []
    for row in rows:
        row_id = row.get(spec.id_key)
        if _is_real_id(row_id):
            if event.has_real_id and row_id == event.event_id and same_scope(row):
                by_id.append(row)
        elif (
            row.get(spec.date_key) == event.game_date
            and row.get(spec.home_key) == event.home_team
            and row.get(spec.away_key) == event.away_team
            and same_scope(row)
        ):
            by_key.append(row)

    candidates = by_id
    if not candidates and by_key:
        if not identity_is_unique:
            return SavedPick(None, "saved rows have no event ID and the match is ambiguous")
        candidates = by_key
    if not candidates:
        return SavedPick(None, "no saved prediction found for this game")

    pregame = []
    for row in candidates:
        stamp = row.get(spec.time_key)
        if isinstance(stamp, datetime) and as_utc(stamp) < kickoff:
            pregame.append((as_utc(stamp), row))
    if not pregame:
        return SavedPick(
            None, "saved predictions exist only from after kickoff or without a timestamp"
        )
    return SavedPick(dict(max(pregame, key=lambda item: item[0])[1]))


@dataclass
class WatchedGame:
    """One deduplicated game on today's slate."""

    event: ScheduledEvent
    entries: tuple[WatchedTeam, ...]
    status: EventStatus
    prediction: Any | None = None
    saved: SavedPick | None = None
    saved_players: Any | None = None
    note: str = ""

    @property
    def kickoff_utc(self) -> datetime | None:
        return None if self.event.kickoff_utc is None else as_utc(self.event.kickoff_utc)

    @property
    def labels(self) -> str:
        return " / ".join(dict.fromkeys(e.label or e.team for e in self.entries))


@dataclass(frozen=True)
class WatchedIssue:
    """Something that prevented a game (or a sport) from being fully handled."""

    sport: str
    league: str
    subject: str
    reason: WatchedSkipReason | EventStatus
    detail: str = ""

    @property
    def is_failure(self) -> bool:
        return self.reason in FAILURE_REASONS


@dataclass
class WatchlistTodayResult:
    day: date
    window_utc: tuple[datetime, datetime]
    games: list[WatchedGame] = field(default_factory=list)
    issues: list[WatchedIssue] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def generated(self) -> list[WatchedGame]:
        return [g for g in self.games if g.prediction is not None]

    @property
    def exit_code(self) -> int:
        """1 only when errors occurred and no prediction could be produced (status-only is fine)."""
        failures = any(i.is_failure for i in self.issues)
        return 1 if failures and not self.generated else 0

    def generated_by_sport(self) -> dict[str, list[WatchedGame]]:
        groups: dict[str, list[WatchedGame]] = {}
        for game in self.generated:
            groups.setdefault(game.event.sport, []).append(game)
        return dict(sorted(groups.items(), key=lambda kv: kv[1][0].kickoff_utc or datetime.max))


def _entries_for(event: ScheduledEvent, entries: Sequence[WatchedTeam]) -> tuple[WatchedTeam, ...]:
    return tuple(
        e
        for e in entries
        if e.sport == event.sport
        and e.league.lower() == event.league.lower()
        and e.team in (event.home_team, event.away_team)
    )


def _locate(adapter: WatchlistSportAdapter, event: ScheduledEvent) -> ScheduledEvent | None:
    """Re-read the schedule and return the current version of `event` (None if it vanished)."""
    assert adapter.list_events is not None
    for candidate in adapter.list_events():
        if candidate.identity == event.identity:
            return candidate
    return None


@dataclass
class _PredictorState:
    predictor: Any = None
    error: Exception | None = None
    loaded: bool = False


def _predictor_failure_reason(error: Exception) -> WatchedSkipReason:
    return (
        WatchedSkipReason.NO_TRAINED_ARTIFACTS
        if isinstance(error, ArtifactsMissingError | FileNotFoundError)
        else WatchedSkipReason.SOURCE_UNAVAILABLE
    )


def _ensure_predictor(
    adapter: WatchlistSportAdapter,
    sport: str,
    state: _PredictorState,
    say: Callable[[str], None],
) -> None:
    """Load the sport's predictor on first use; remember a failure for later games."""
    if state.loaded:
        return
    state.loaded = True
    try:
        state.predictor = adapter.load_predictor()
    except Exception as exc:
        state.error = exc
    if state.error is not None:
        say(f"{sport}: skipped ({_predictor_failure_reason(state.error).value})")


def _sync_sport(
    adapter: WatchlistSportAdapter,
    sport: str,
    result: WatchlistTodayResult,
    say: Callable[[str], None],
) -> None:
    say(f"{sport}: syncing live data...")
    started = time.perf_counter()
    try:
        adapter.sync()
    except Exception as exc:
        result.warnings.append(
            f"{sport}: live sync failed ({exc}); cached schedules may be incomplete or stale."
        )
        say(f"{sport}: live sync failed; using cached data")
    else:
        say(f"{sport}: sync done in {time.perf_counter() - started:.0f}s")


def _slate_for_today(
    sport: str,
    teams: Sequence[WatchedTeam],
    events: Sequence[ScheduledEvent],
    window: tuple[date, datetime, datetime],
    result: WatchlistTodayResult,
) -> dict[tuple[Any, ...], tuple[ScheduledEvent, tuple[WatchedTeam, ...]]]:
    day, start, end = window
    slate: dict[tuple[Any, ...], tuple[ScheduledEvent, tuple[WatchedTeam, ...]]] = {}
    for event in events:
        involved = _entries_for(event, teams)
        if not involved:
            continue
        if event.kickoff_utc is None:
            near = event.game_date is not None and abs((event.game_date - day).days) <= 1
            if near:
                result.issues.append(
                    WatchedIssue(
                        sport,
                        event.league,
                        f"{event.away_team} @ {event.home_team} ({event.game_date})",
                        EventStatus.UNRELIABLE_KICKOFF,
                        "kickoff time is missing; not assigned to any day",
                    )
                )
            continue
        if start <= as_utc(event.kickoff_utc) < end:
            slate.setdefault(event.identity, (event, involved))
    return slate


def _handle_slate_game(
    adapter: WatchlistSportAdapter,
    sport: str,
    game: WatchedGame,
    state: _PredictorState,
    result: WatchlistTodayResult,
    read_clock: Callable[[], datetime],
    say: Callable[[str], None],
) -> None:
    event = game.event
    label = f"{event.away_team} @ {event.home_team}"
    _ensure_predictor(adapter, sport, state, say)
    if state.error is not None:
        reason = _predictor_failure_reason(state.error)
        game.note = f"no prediction: {state.error}"
        result.issues.append(WatchedIssue(sport, event.league, label, reason, str(state.error)))
    else:
        _predict_unstarted(adapter, state.predictor, game, result, read_clock, label, say)


def _handle_slate_concurrently(
    adapter: WatchlistSportAdapter,
    sport: str,
    games: Sequence[WatchedGame],
    state: _PredictorState,
    result: WatchlistTodayResult,
    read_clock: Callable[[], datetime],
    say: Callable[[str], None],
    budget: ExecutionBudget,
) -> None:
    upcoming = [g for g in games if g.status is EventStatus.UPCOMING]
    _ensure_predictor(adapter, sport, state, say)
    if state.error is not None or adapter.predict_event is None or adapter.persist is None:
        for game in upcoming:  # the sequential handler reports these cases per game
            _handle_slate_game(adapter, sport, game, state, result, read_clock, say)
        return

    def label_of(game: WatchedGame) -> str:
        return f"{game.event.away_team} @ {game.event.home_team}"

    with use_budget(budget):
        outcomes = run_matchups(
            lambda g: _infer(adapter, state.predictor, g.event, read_clock, label_of(g)),
            upcoming,
            workers=budget.matchup_workers,
            budget=budget,
            stop_on_error=False,
        )
    for game, outcome in zip(upcoming, outcomes, strict=True):
        label = label_of(game)
        inference = outcome.value
        if inference is None:
            error = str(outcome.error)
            inference = _Inference(
                game.event,
                issue=_issue(game.event, label, error),
                note=f"prediction failed: {error}",
            )
        if _accept_inference(game, inference, result):
            say(f"{game.event.sport}: predicting {label}...")
            _commit_prediction(
                adapter, state.predictor, game, inference.prediction, result, read_clock, label
            )


def run_watchlist_today(
    entries: Iterable[WatchedTeam],
    adapters: Mapping[str, WatchlistSportAdapter],
    *,
    clock: Callable[[], datetime] | None = None,
    tz: tzinfo | None = None,
    on_event: Callable[[str], None] | None = None,
    budget: ExecutionBudget | None = None,
) -> WatchlistTodayResult:
    """Build today's watched slate (see module docstring). Never aborts on a per-game failure.

    With an opt-in `budget` (matchup workers > 1) a sport's upcoming games are inferred
    concurrently, but every game is still re-verified (fresh schedule read and live clock) and
    recorded one at a time, in slate order, immediately after its own check.
    """
    read_clock = clock if clock is not None else (lambda: datetime.now(tz=UTC))
    now = as_utc(read_clock())  # frozen for the whole invocation's day and status decisions
    day, start, end = local_day_bounds(now, tz)
    result = WatchlistTodayResult(day=day, window_utc=(start, end))

    def say(message: str) -> None:
        if on_event is not None:
            on_event(message)

    by_sport: dict[str, list[WatchedTeam]] = {}
    for entry in entries:
        by_sport.setdefault(entry.sport, []).append(entry)

    for sport, teams in by_sport.items():
        adapter = adapters.get(sport)
        if adapter is None or adapter.list_events is None:
            for t in teams:
                result.issues.append(
                    WatchedIssue(
                        sport,
                        t.league,
                        t.team,
                        WatchedSkipReason.SOURCE_UNAVAILABLE,
                        f"no schedule support for '{sport}'",
                    )
                )
            continue

        _sync_sport(adapter, sport, result, say)

        try:
            events = list(adapter.list_events())
        except Exception as exc:
            for t in teams:
                result.issues.append(
                    WatchedIssue(
                        sport,
                        t.league,
                        t.team,
                        WatchedSkipReason.SOURCE_UNAVAILABLE,
                        f"schedule unavailable: {exc}",
                    )
                )
            continue

        slate = _slate_for_today(sport, teams, events, (day, start, end), result)
        state = _PredictorState()
        games = [
            WatchedGame(event, involved, classify_event(event, now))
            for event, involved in sorted(
                slate.values(),
                key=lambda item: (as_utc(item[0].kickoff_utc or now), item[0].event_id or 0),
            )
        ]
        result.games.extend(games)
        n_upcoming = sum(g.status is EventStatus.UPCOMING for g in games)
        if (
            budget is not None
            and budget.matchup_workers > 1
            and adapter.parallel_safe
            and n_upcoming > 1
        ):
            _handle_slate_concurrently(
                adapter, sport, games, state, result, read_clock, say, budget
            )
            for game in games:
                if game.prediction is None:
                    _attach_saved(adapter, game, events)
            continue
        for game in games:
            if game.status is EventStatus.UPCOMING:
                _handle_slate_game(adapter, sport, game, state, result, read_clock, say)
            if game.prediction is None:
                _attach_saved(adapter, game, events)

    result.games.sort(
        key=lambda g: (g.kickoff_utc or datetime.max.replace(tzinfo=UTC), g.event.sport)
    )
    return result


def _demote(game: WatchedGame, status: EventStatus, note: str) -> None:
    game.status = status
    game.prediction = None
    game.note = note


@dataclass
class _Inference:
    """Outcome of the pre-inference check and the inference of one game (no state is touched).

    Exactly one of `prediction`, `demoted` (schedule no longer upcoming) or `issue` is set.
    """

    event: ScheduledEvent
    prediction: Any | None = None
    demoted: EventStatus | None = None
    issue: WatchedIssue | None = None
    note: str = ""


def _issue(event: ScheduledEvent, label: str, detail: str) -> WatchedIssue:
    return WatchedIssue(
        event.sport, event.league, label, WatchedSkipReason.SOURCE_UNAVAILABLE, detail
    )


def _infer(
    adapter: WatchlistSportAdapter,
    predictor: Any,
    event: ScheduledEvent,
    read_clock: Callable[[], datetime],
    label: str,
    say: Callable[[str], None] | None = None,
) -> _Inference:
    """Re-read the schedule and clock, then predict the event (never writes the ledger).

    Safe to run on a worker thread: it only reads shared state and returns a result.
    """
    assert adapter.predict_event is not None
    try:
        current = _locate(adapter, event)
    except Exception as exc:
        return _Inference(event, issue=_issue(event, label, str(exc)))
    status = EventStatus.UNKNOWN if current is None else classify_event(current, read_clock())
    if current is not None:
        event = current
    if status is not EventStatus.UPCOMING:
        return _Inference(event, demoted=status)

    if say is not None:
        say(f"{event.sport}: predicting {label}...")
    try:
        prediction = adapter.predict_event(predictor, event)
    except Exception as exc:
        return _Inference(
            event, issue=_issue(event, label, str(exc)), note=f"prediction failed: {exc}"
        )
    return _Inference(event, prediction=prediction)


def _accept_inference(
    game: WatchedGame, inference: _Inference, result: WatchlistTodayResult
) -> bool:
    """Apply an inference to the game/result; True when a prediction is ready to be committed."""
    game.event = inference.event
    if inference.demoted is not None:
        _demote(
            game, inference.demoted, "schedule changed before prediction; no prediction generated"
        )
    if inference.note:
        game.note = inference.note
    if inference.issue is not None:
        result.issues.append(inference.issue)
    return inference.prediction is not None


def _predict_unstarted(
    adapter: WatchlistSportAdapter,
    predictor: Any,
    game: WatchedGame,
    result: WatchlistTodayResult,
    read_clock: Callable[[], datetime],
    label: str,
    say: Callable[[str], None],
) -> None:
    event = game.event
    if adapter.predict_event is None or adapter.persist is None:
        result.issues.append(
            WatchedIssue(
                event.sport,
                event.league,
                label,
                WatchedSkipReason.SOURCE_UNAVAILABLE,
                "adapter cannot predict a single event",
            )
        )
        return
    inference = _infer(adapter, predictor, event, read_clock, label, say)
    if _accept_inference(game, inference, result):
        _commit_prediction(
            adapter, predictor, game, inference.prediction, result, read_clock, label
        )


def _commit_prediction(
    adapter: WatchlistSportAdapter,
    predictor: Any,
    game: WatchedGame,
    prediction: Any,
    result: WatchlistTodayResult,
    read_clock: Callable[[], datetime],
    label: str,
) -> None:
    """Re-verify the game with a fresh schedule read and the live clock, then record it.

    The check and the ledger write are adjacent for every game, so a game that starts at any
    point before its own write is discarded rather than recorded.
    """
    assert adapter.persist is not None
    event = game.event
    # Re-verify with the live clock and a fresh schedule read before anything is recorded.
    try:
        current = _locate(adapter, event)
    except Exception as exc:
        game.note = f"prediction discarded: could not re-verify the schedule ({exc})"
        result.issues.append(
            WatchedIssue(
                event.sport, event.league, label, WatchedSkipReason.SOURCE_UNAVAILABLE, str(exc)
            )
        )
        return
    status = EventStatus.UNKNOWN if current is None else classify_event(current, read_clock())
    if status is not EventStatus.UPCOMING:
        if current is not None:
            game.event = current
        _demote(
            game,
            status,
            "game started while predicting; the generated prediction was discarded, not recorded",
        )
        return

    try:
        adapter.persist(predictor, prediction)
    except Exception as exc:
        game.note = f"prediction not recorded in the ledger: {exc}"
        result.warnings.append(f"{event.sport} {label}: ledger write failed ({exc}).")
    game.prediction = prediction


def _attach_saved(
    adapter: WatchlistSportAdapter, game: WatchedGame, events: Sequence[ScheduledEvent]
) -> None:
    event = game.event
    if adapter.load_ledger is None or adapter.ledger_spec is None:
        game.saved = SavedPick(None, "this sport has no prediction ledger")
        return
    try:
        rows = adapter.load_ledger()
    except Exception as exc:
        game.saved = SavedPick(None, f"prediction ledger unreadable ({exc})")
        return
    twins = [
        e
        for e in events
        if e.sport == event.sport
        and e.league == event.league
        and e.game_date == event.game_date
        and e.home_team == event.home_team
        and e.away_team == event.away_team
        and e.event_seq == event.event_seq
    ]
    game.saved = select_pregame_row(
        rows, event, adapter.ledger_spec, identity_is_unique=len(twins) <= 1
    )
    if game.saved.row is not None and adapter.saved_players is not None:
        try:
            game.saved_players = adapter.saved_players(event, game.saved.row)
        except Exception:
            game.saved_players = None


__all__ = [
    "EventStatus",
    "SavedPick",
    "WatchedGame",
    "WatchedIssue",
    "WatchlistTodayResult",
    "classify_event",
    "local_day_bounds",
    "run_watchlist_today",
    "select_pregame_row",
]
