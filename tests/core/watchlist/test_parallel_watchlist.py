"""Concurrent watchlist runs (`--watched` next games and `--watched --today`) match sequential."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any

import polars as pl

from sports_ml.core.data.concurrency import ConcurrencyLimits, ExecutionBudget
from sports_ml.core.data.locks import file_lock
from sports_ml.core.modeling.ledger import append_ledger_row
from sports_ml.core.watchlist.watchlist import (
    GameSlot,
    LedgerSpec,
    ScheduledEvent,
    WatchedTeam,
    WatchlistSportAdapter,
    run_watchlist_predictions,
)
from sports_ml.core.watchlist.watchlist_silver import team_has_upcoming
from sports_ml.core.watchlist.watchlist_today import EventStatus, run_watchlist_today

NOW = datetime(2026, 1, 10, 12, tzinfo=UTC)
SPEC = LedgerSpec("game_id", "game_date", "event_seq", "league")


def _budget(workers: int) -> ExecutionBudget | None:
    return ExecutionBudget(ConcurrencyLimits(matchup_workers=workers)) if workers > 1 else None


class _Tracker:
    """Records how many calls overlap, so tests can prove (non-)concurrency."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active = 0
        self.peak = 0

    def hold(self, seconds: float = 0.05) -> None:
        with self._lock:
            self._active += 1
            self.peak = max(self.peak, self._active)
        time.sleep(seconds)
        with self._lock:
            self._active -= 1


@dataclass(frozen=True)
class _Pred:
    game_id: int
    kickoff: datetime
    final: bool = False


def _team(team: str, sport: str = "hockey") -> WatchedTeam:
    return WatchedTeam(sport=sport, league="nhl", team=team)


# ----------------------------------------------------------------------------- next games


@dataclass
class _NextGames:
    games: dict[str, list[tuple[int, bool]]]
    ledger: Path
    fail_on: dict[str, int] = field(default_factory=dict)
    tracker: _Tracker = field(default_factory=_Tracker)

    def adapter(self, *, parallel_safe: bool = True) -> WatchlistSportAdapter:
        def predict(_p: Any, entry: WatchedTeam, n: int) -> list[_Pred]:
            out: list[_Pred] = []
            for k, (gid, final) in enumerate(self.games[entry.team][:n]):
                self.tracker.hold()
                if self.fail_on.get(entry.team) == k:
                    raise RuntimeError(f"{entry.team} game {gid} failed")
                kickoff = NOW + timedelta(hours=gid % 1000)
                append_ledger_row(
                    self.ledger, pl.DataFrame({"team": [entry.team], "game_id": [gid]})
                )
                out.append(_Pred(gid, kickoff, final))
            return out

        return WatchlistSportAdapter(
            "hockey",
            lambda: None,
            lambda: object(),
            predict,
            lambda pred: GameSlot(pred.kickoff, pred.final),
            parallel_safe=parallel_safe,
        )


def _snapshot(result: Any, ledger: Path) -> dict[str, Any]:
    return {
        "predictions": [(p.entry.team, p.prediction.game_id) for p in result.predictions],
        "skips": [(s.entry.team, s.reason.value, s.detail) for s in result.skips],
        "ledger": pl.read_parquet(ledger).rows() if ledger.exists() else [],
    }


def _games() -> dict[str, list[tuple[int, bool]]]:
    return {
        "BOS": [(1001, False), (1002, False)],
        "TOR": [(1001, False), (1003, False)],  # BOS and TOR share game 1001
        "COL": [(2001, False), (2002, False), (2003, False)],  # fails on its second game
        "SEA": [(3001, False)],
        "LAK": [(4001, True)],  # only a finished game: still recorded, then NO_UPCOMING_GAME
        "NYR": [(5001, False)],
    }


def _run_next(tmp_path: Path, workers: int, **kwargs: Any) -> tuple[dict[str, Any], _NextGames]:
    state = _NextGames(_games(), tmp_path / f"ledger_{workers}.parquet", fail_on={"COL": 1})
    adapters = {"hockey": state.adapter(**kwargs)}
    result = run_watchlist_predictions(
        [_team(t) for t in state.games], adapters, n_games=2, budget=_budget(workers)
    )
    return _snapshot(result, state.ledger), state


def test_concurrent_next_games_match_sequential_results_skips_and_ledger(tmp_path: Path) -> None:
    sequential, sequential_state = _run_next(tmp_path, 1)
    parallel, parallel_state = _run_next(tmp_path, 3)

    assert parallel == sequential
    assert sequential_state.tracker.peak == 1 and parallel_state.tracker.peak == 3
    skips = {team: reason for team, reason, _ in sequential["skips"]}
    assert skips == {"COL": "SOURCE_UNAVAILABLE", "LAK": "NO_UPCOMING_GAME"}
    # COL's first game was recorded before its second failed; the finished LAK game too.
    assert (("COL", 2001) in sequential["ledger"]) and (("LAK", 4001) in sequential["ledger"])
    assert ("COL", 2002) not in sequential["ledger"]
    # BOS and TOR both predict the shared game, exactly as in the sequential run.
    assert [row for row in sequential["ledger"] if row[1] == 1001] == [("BOS", 1001), ("TOR", 1001)]


def test_an_adapter_that_is_not_parallel_safe_stays_sequential(tmp_path: Path) -> None:
    sequential, _ = _run_next(tmp_path, 1)
    guarded, state = _run_next(tmp_path, 4, parallel_safe=False)

    assert guarded == sequential and state.tracker.peak == 1


# ----------------------------------------------------------------------------- --today


@dataclass
class _Today:
    events: list[ScheduledEvent]
    tracker: _Tracker = field(default_factory=_Tracker)
    clock: datetime = NOW
    persisted: list[str] = field(default_factory=list)
    predicted: list[int] = field(default_factory=list)
    fail_predict: set[int] = field(default_factory=set)
    on_predicted: Callable[[ScheduledEvent], None] | None = None
    list_error: Exception | None = None
    ledger_path: Path | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def adapter(self, *, parallel_safe: bool = True) -> WatchlistSportAdapter:
        def list_events() -> list[ScheduledEvent]:
            if self.list_error is not None:
                raise self.list_error
            return list(self.events)

        def predict(_p: Any, event: ScheduledEvent) -> _Pred:
            self.tracker.hold()
            if event.event_id in self.fail_predict:
                raise RuntimeError("starting lineup unavailable")
            with self._lock:
                self.predicted.append(event.event_id or 0)
            if self.on_predicted is not None:
                self.on_predicted(event)
            return _Pred(event.event_id or 0, event.kickoff_utc or NOW)

        def persist(_p: Any, pred: _Pred) -> None:
            if self.ledger_path is not None:
                append_ledger_row(self.ledger_path, pl.DataFrame({"game_id": [pred.game_id]}))
            self.persisted.append(f"{pred.game_id}")

        return WatchlistSportAdapter(
            "hockey",
            lambda: None,
            lambda: object(),
            lambda *a: [],
            lambda pred: GameSlot(NOW, False),
            list_events=list_events,
            predict_event=predict,
            persist=persist,
            load_ledger=lambda: [],
            ledger_spec=SPEC,
            parallel_safe=parallel_safe,
        )

    def run(self, workers: int, teams: list[str], **kwargs: Any) -> Any:
        return run_watchlist_today(
            [_team(t) for t in teams],
            {"hockey": self.adapter(**kwargs)},
            clock=lambda: self.clock,
            tz=UTC,
            budget=_budget(workers),
        )


def _event(
    gid: int, home: str, away: str, hours: float, *, seq: int = 1, state: str = "FUT"
) -> ScheduledEvent:
    return ScheduledEvent(
        "hockey",
        "nhl",
        home,
        away,
        date(2026, 1, 10),
        NOW + timedelta(hours=hours),
        state,
        event_id=gid,
        event_seq=seq,
    )


def _slate() -> list[ScheduledEvent]:
    return [
        _event(1, "BOS", "TOR", 1),
        _event(2, "COL", "VGK", 2),
        _event(3, "SEA", "LAK", 3, seq=1),
        _event(4, "SEA", "LAK", 6, seq=2),  # second game of a doubleheader
        _event(5, "NYR", "NJD", 4),
        _event(6, "DAL", "MIN", -2, state="LIVE"),  # already started: status only
    ]


TEAMS = ["BOS", "TOR", "COL", "SEA", "NYR", "DAL"]  # BOS@TOR has both sides watched


def _today_snapshot(result: Any, state: _Today) -> dict[str, Any]:
    return {
        "games": [
            (g.event.event_id, g.event.event_seq, g.status.value, g.note, g.prediction)
            for g in result.games
        ],
        "issues": [(i.subject, i.reason.value, i.detail) for i in result.issues],
        "warnings": result.warnings,
        "persisted": state.persisted,
    }


def test_concurrent_today_matches_sequential_and_records_in_slate_order() -> None:
    snapshots = []
    peaks = []
    for workers in (1, 4):
        state = _Today(_slate())
        snapshots.append(_today_snapshot(state.run(workers, TEAMS), state))
        peaks.append(state.tracker.peak)

    assert snapshots[0] == snapshots[1]
    assert peaks == [1, 4]
    assert snapshots[0]["persisted"] == ["1", "2", "3", "5", "4"]  # kickoff order, one BOS@TOR
    started = next(g for g in snapshots[0]["games"] if g[0] == 6)
    assert started[2] == EventStatus.STARTED.value and started[4] is None


def test_a_game_that_starts_during_the_run_is_discarded_not_recorded() -> None:
    snapshots = []
    for workers in (1, 4):
        events = _slate()
        events[1] = _event(2, "COL", "VGK", 0.5)  # the earliest kickoff
        state = _Today(events)

        def start_game_two(event: ScheduledEvent, state: _Today = state) -> None:
            if event.event_id == 2:  # the clock passes game 2's kickoff; the rest stay upcoming
                state.clock = NOW + timedelta(minutes=45)

        state.on_predicted = start_game_two
        snapshots.append(_today_snapshot(state.run(workers, TEAMS), state))

    assert snapshots[0] == snapshots[1]
    game2 = next(g for g in snapshots[1]["games"] if g[0] == 2)
    assert game2[2] == EventStatus.STARTED.value and game2[4] is None
    assert "discarded" in game2[3]
    assert snapshots[1]["persisted"] == ["1", "3", "5", "4"]  # never game 2


def test_a_delayed_write_is_still_checked_against_the_live_clock_first() -> None:
    # Concurrent inference finishes before any write; each write re-checks the clock, so a game
    # that kicks off in between is discarded even though it was predicted while upcoming.
    state = _Today(_slate())

    def advance_after_all_inference(event: ScheduledEvent) -> None:
        if len(state.predicted) == 5:
            state.clock = NOW + timedelta(hours=1, minutes=30)  # game 1 (kickoff +1h) starts

    state.on_predicted = advance_after_all_inference
    result = state.run(4, TEAMS)

    game1 = next(g for g in result.games if g.event.event_id == 1)
    assert game1.status is EventStatus.STARTED and game1.prediction is None
    assert state.persisted == ["2", "3", "5", "4"]


def test_a_game_that_starts_while_waiting_for_the_ledger_lock_is_not_recorded(
    tmp_path: Path,
) -> None:
    ledger = tmp_path / "ledger.parquet"
    state = _Today([_event(1, "BOS", "TOR", 1)], ledger_path=ledger)
    predicted = threading.Event()
    state.on_predicted = lambda _event: predicted.set()
    outcome: list[Any] = []

    with file_lock(ledger):  # another writer holds the ledger while the run verifies and queues
        runner = threading.Thread(target=lambda: outcome.append(state.run(1, ["BOS"])))
        runner.start()
        assert predicted.wait(5)
        time.sleep(0.3)  # the run has passed its pregame check and is now waiting for the lock
        state.clock = NOW + timedelta(hours=2)  # kickoff passes before the lock is released
    runner.join(10)

    game = outcome[0].games[0]
    assert game.status is EventStatus.STARTED and game.prediction is None
    assert "discarded" in game.note
    assert state.persisted == [] and not ledger.exists()


def test_failed_reverification_discards_every_unverifiable_prediction() -> None:
    state = _Today(_slate())

    def break_schedule_reads(event: ScheduledEvent) -> None:
        if len(state.predicted) == 5:  # all inference is done; now the schedule breaks
            state.list_error = OSError("schedule unreadable")

    state.on_predicted = break_schedule_reads
    result = state.run(4, TEAMS)

    assert state.persisted == [] and not result.generated
    assert sum("could not re-verify" in g.note for g in result.games) == 5


def test_a_player_or_lineup_failure_is_isolated_to_its_game() -> None:
    snapshots = []
    for workers in (1, 4):
        state = _Today(_slate())
        state.fail_predict = {2}
        result = state.run(workers, TEAMS)
        snapshots.append(_today_snapshot(result, state))

    assert snapshots[0] == snapshots[1]
    assert snapshots[0]["persisted"] == ["1", "3", "5", "4"]
    assert [i for i in snapshots[0]["issues"] if "lineup unavailable" in i[2]]
    game2 = next(g for g in snapshots[0]["games"] if g[0] == 2)
    assert game2[3].startswith("prediction failed")


def test_adapters_that_are_not_parallel_safe_run_one_game_at_a_time() -> None:
    state = _Today(_slate())
    result = state.run(4, TEAMS, parallel_safe=False)

    assert state.tracker.peak == 1 and len(result.generated) == 5


# ----------------------------------------------------------------------------- off-season skip


def _schedule(tmp_path: Path, rows: list[tuple[str, str, str, str, int]]) -> Path:
    path = tmp_path / "games.parquet"
    pl.DataFrame(
        {
            "home_team": [r[0] for r in rows],
            "away_team": [r[1] for r in rows],
            "game_state": [r[2] for r in rows],
            "game_date": [date.fromisoformat(r[3]) for r in rows],
            "start_time_utc": [NOW + timedelta(days=r[4]) for r in rows],
            "event_seq": [1] * len(rows),
            "game_id": list(range(len(rows))),
        }
    ).write_parquet(path)
    return path


def test_team_has_upcoming_mirrors_each_sports_selection(tmp_path: Path) -> None:
    path = _schedule(
        tmp_path,
        [
            ("LAD", "SDP", "FINAL", "2025-09-01", -3),
            ("LAD", "SFG", "FINAL", "2025-09-27", -2),
            ("TOR", "BOS", "FINAL", "2025-09-20", -2),
            ("TOR", "NYY", "LIVE", "2025-09-27", -1),
            ("COL", "VGK", "FUT", "2026-01-12", 1),
        ],
    )

    assert not team_has_upcoming(path, "LAD", 1)  # only finished games: nothing to predict
    assert team_has_upcoming(path, "COL", 1)
    assert team_has_upcoming(path, "TOR", 1)  # any non-FINAL game qualifies
    # Baseball picks FUT games, else the last N games, which can include a game in progress.
    assert not team_has_upcoming(path, "LAD", 2, fut_only=True)
    assert team_has_upcoming(path, "TOR", 1, fut_only=True)
    assert team_has_upcoming(path, "TOR", 1, fut_only=True) is not False
    assert team_has_upcoming(path, "ZZZ", 1)  # unknown teams fall through to the predictor
    assert team_has_upcoming(tmp_path / "missing.parquet", "LAD", 1)


def test_a_team_with_no_unplayed_game_is_skipped_without_predicting_or_writing(
    tmp_path: Path,
) -> None:
    for workers in (1, 4):
        state = _NextGames(_games(), tmp_path / f"ledger_{workers}.parquet", fail_on={"COL": 1})
        adapter = state.adapter()
        adapter = WatchlistSportAdapter(
            adapter.sport,
            adapter.sync,
            adapter.load_predictor,
            adapter.predict,
            adapter.locate,
            has_upcoming=lambda entry, n: entry.team != "LAK",
        )
        result = run_watchlist_predictions(
            [_team(t) for t in state.games], {"hockey": adapter}, n_games=2, budget=_budget(workers)
        )

        skips = {s.entry.team: (s.reason.value, s.detail) for s in result.skips}
        assert skips["LAK"] == ("NO_UPCOMING_GAME", "no scheduled game")
        ledger = pl.read_parquet(state.ledger)
        assert ("LAK", 4001) not in ledger.rows()  # no post-game row for a finished game
        assert ("BOS", 1001) in ledger.rows()


def test_a_failing_preflight_falls_back_to_predicting(tmp_path: Path) -> None:
    state = _NextGames(_games(), tmp_path / "ledger.parquet")
    base = state.adapter()

    def broken(entry: WatchedTeam, n: int) -> bool:
        raise OSError("schedule unreadable")

    adapter = WatchlistSportAdapter(
        base.sport, base.sync, base.load_predictor, base.predict, base.locate, has_upcoming=broken
    )
    result = run_watchlist_predictions([_team("SEA")], {"hockey": adapter}, n_games=1)

    assert [(p.entry.team, p.prediction.game_id) for p in result.predictions] == [("SEA", 3001)]


# ----------------------------------------------------------------------------- concurrent sports


def _sport_budget(sports: int, matchups: int = 1) -> ExecutionBudget | None:
    if sports == 1 and matchups == 1:
        return None
    return ExecutionBudget(ConcurrencyLimits(sport_workers=sports, matchup_workers=matchups))


@dataclass
class _Sports:
    """Three sports with their own sync, predictor and ledger; one overlap tracker for syncs."""

    tmp_path: Path
    sync_tracker: _Tracker = field(default_factory=_Tracker)
    events: list[str] = field(default_factory=list)
    sync_error: set[str] = field(default_factory=set)
    preflight_missing: set[str] = field(default_factory=set)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def ledger(self, sport: str) -> Path:
        return self.tmp_path / f"{sport}.parquet"

    def adapter(self, sport: str) -> WatchlistSportAdapter:
        from sports_ml.core.watchlist.watchlist import ArtifactsMissingError

        def preflight() -> None:
            if sport in self.preflight_missing:
                raise ArtifactsMissingError(f"no {sport} bundle")

        def sync() -> None:
            self.sync_tracker.hold(0.06)
            if sport in self.sync_error:
                raise RuntimeError(f"{sport} feed down")

        def predict(_p: Any, entry: WatchedTeam, n: int) -> list[_Pred]:
            gid = sum(map(ord, sport + entry.team))
            append_ledger_row(
                self.ledger(sport), pl.DataFrame({"team": [entry.team], "game_id": [gid]})
            )
            return [_Pred(gid, NOW + timedelta(hours=gid % 50))]

        return WatchlistSportAdapter(
            sport,
            sync,
            lambda: object(),
            predict,
            lambda pred: GameSlot(pred.kickoff, pred.final),
            preflight=preflight,
        )


def _multi_snapshot(result: Any, state: _Sports) -> dict[str, Any]:
    return {
        "predictions": [
            (p.entry.sport, p.entry.team, p.prediction.game_id) for p in result.predictions
        ],
        "skips": [(s.entry.sport, s.entry.team, s.reason.value) for s in result.skips],
        "warnings": result.warnings,
        "ledgers": {
            sport: pl.read_parquet(state.ledger(sport)).rows()
            for sport in ("hockey", "soccer", "baseball")
            if state.ledger(sport).exists()
        },
    }


def _multi_entries() -> list[WatchedTeam]:
    return [
        _team("COL"),
        _team("BOS"),
        _team("ARS", "soccer"),
        _team("MCI", "soccer"),
        _team("LAD", "baseball"),
        _team("KC", "football"),  # no adapter: a skip, in sport order
    ]


def test_sports_sync_and_predict_concurrently_with_identical_results(tmp_path: Path) -> None:
    snapshots = []
    peaks = []
    for workers in (1, 2):
        state = _Sports(tmp_path / str(workers))
        state.tmp_path.mkdir()
        state.sync_error = {"soccer"}
        adapters = {s: state.adapter(s) for s in ("hockey", "soccer", "baseball")}
        result = run_watchlist_predictions(
            _multi_entries(), adapters, budget=_sport_budget(workers, matchups=2)
        )
        snapshots.append(_multi_snapshot(result, state))
        peaks.append(state.sync_tracker.peak)

    assert peaks == [1, 2]
    assert snapshots[0] == snapshots[1]
    assert snapshots[0]["warnings"] == [
        "soccer: live sync failed (soccer feed down); using cached data."
    ]
    assert snapshots[0]["skips"] == [("football", "KC", "SOURCE_UNAVAILABLE")]


def test_a_sport_without_a_bundle_is_skipped_while_the_others_run(tmp_path: Path) -> None:
    results = []
    for workers in (1, 2):
        state = _Sports(tmp_path / str(workers))
        state.tmp_path.mkdir()
        state.preflight_missing = {"hockey"}
        adapters = {s: state.adapter(s) for s in ("hockey", "soccer", "baseball")}
        result = run_watchlist_predictions(
            _multi_entries(), adapters, budget=_sport_budget(workers)
        )
        results.append(_multi_snapshot(result, state))

    assert results[0] == results[1]
    assert [s[2] for s in results[0]["skips"] if s[0] == "hockey"] == ["NO_TRAINED_ARTIFACTS"] * 2
    assert {p[0] for p in results[0]["predictions"]} == {"soccer", "baseball"}
    assert "hockey" not in results[0]["ledgers"]  # nothing synced or written for the skipped sport


def test_today_runs_sports_concurrently_with_identical_results() -> None:
    def build(workers: int) -> tuple[Any, list[_Today]]:
        states = {
            "hockey": _Today(_slate()),
            "soccer": _Today([replace(e, sport="soccer") for e in _slate()]),
        }
        adapters = {}
        for sport, state in states.items():
            adapter = state.adapter()
            adapters[sport] = WatchlistSportAdapter(
                sport,
                partial(state.tracker.hold, 0.06),
                adapter.load_predictor,
                adapter.predict,
                adapter.locate,
                list_events=adapter.list_events,
                predict_event=adapter.predict_event,
                persist=adapter.persist,
                load_ledger=adapter.load_ledger,
                ledger_spec=adapter.ledger_spec,
            )
        teams = [
            WatchedTeam(sport=s, league="nhl", team=t)
            for s in states
            for t in ("BOS", "COL", "NYR")
        ]
        result = run_watchlist_today(
            teams, adapters, clock=lambda: NOW, tz=UTC, budget=_sport_budget(workers)
        )
        return result, list(states.values())

    sequential, seq_states = build(1)
    concurrent, par_states = build(2)

    def summary(result: Any) -> list[Any]:
        return [
            (g.event.sport, g.event.event_id, g.status.value, g.prediction) for g in result.games
        ]

    assert summary(concurrent) == summary(sequential)
    assert [s.persisted for s in par_states] == [s.persisted for s in seq_states]
    assert all(s.persisted for s in par_states)
