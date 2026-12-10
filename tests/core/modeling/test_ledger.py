"""Captured ledger writes and ordered concurrent matchups (`core/modeling/ledger.py`)."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import polars as pl
import pytest

from sports_ml.core.data.concurrency import (
    ConcurrencyLimits,
    ExecutionBudget,
    LoadOnceCache,
    active_budget,
    ambient_provider_slot,
    map_ordered,
    use_budget,
)
from sports_ml.core.modeling.ledger import (
    append_ledger_row,
    capture_ledger_writes,
    replay_ledger_writes,
    run_matchups,
    select_team_games,
)


def test_select_team_games_includes_both_sides_and_orders_doubleheaders() -> None:
    joined = pl.DataFrame(
        {
            "game_date": ["2025-05-01", "2025-05-02", "2025-05-02", "2025-05-03"],
            "home_team": ["NYY", "BOS", "NYY", "BOS"],
            "away_team": ["BOS", "NYY", "BOS", "NYY"],
            "event_seq": [1, 1, 2, 1],
        }
    )

    selected = select_team_games(
        joined,
        team="NYY",
        last_games=3,
        date_col="game_date",
        home_col="home_team",
        away_col="away_team",
        sort_cols=("event_seq",),
    )

    assert selected["event_seq"].to_list() == [1, 2, 1]
    assert selected["game_date"].to_list() == [
        "2025-05-02",
        "2025-05-02",
        "2025-05-03",
    ]


def _row(value: int) -> pl.DataFrame:
    return pl.DataFrame({"game": [value]})


def _games(path: Path) -> list[int]:
    return pl.read_parquet(path)["game"].to_list() if path.exists() else []


def test_capture_defers_writes_until_replayed_in_order(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.parquet"

    with capture_ledger_writes() as writes:
        append_ledger_row(ledger, _row(1))
        append_ledger_row(ledger, _row(2))
    assert not ledger.exists()
    assert [w.new_rows["game"][0] for w in writes] == [1, 2]

    replay_ledger_writes(writes)
    assert _games(ledger) == [1, 2]


def test_replay_inside_an_outer_capture_is_captured_again(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.parquet"
    with capture_ledger_writes() as inner:
        append_ledger_row(ledger, _row(1))
    with capture_ledger_writes() as outer:
        replay_ledger_writes(inner)

    assert not ledger.exists() and len(outer) == 1


@pytest.mark.parametrize("workers", [2, 4])
def test_concurrent_matchups_write_in_input_order_regardless_of_timing(
    tmp_path: Path, workers: int
) -> None:
    ledger = tmp_path / "ledger.parquet"

    def predict(game: int) -> int:
        time.sleep(0.05 if game % 2 else 0.0)  # odd games finish last
        append_ledger_row(ledger, _row(game))
        return game * 10

    outcomes = run_matchups(predict, list(range(8)), workers=workers)
    for outcome in outcomes:
        replay_ledger_writes(outcome.writes)

    assert [o.value for o in outcomes] == [g * 10 for g in range(8)]
    assert _games(ledger) == list(range(8))


def test_a_failure_keeps_earlier_rows_and_drops_everything_after_it(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.parquet"

    def predict(game: int) -> int:
        if game == 3:
            time.sleep(0.05)  # the failure is reported after later games have already finished
            append_ledger_row(ledger, _row(300))  # a row written before the game failed
            raise ValueError("game 3 failed")
        append_ledger_row(ledger, _row(game))
        return game

    outcomes = run_matchups(predict, list(range(8)), workers=4)
    for outcome in outcomes:
        replay_ledger_writes(outcome.writes)

    assert len(outcomes) == 4 and isinstance(outcomes[-1].error, ValueError)
    assert _games(ledger) == [0, 1, 2, 300]


def test_a_slow_earlier_game_is_never_skipped_by_a_later_failure() -> None:
    started = threading.Event()

    def predict(game: int) -> int:
        if game == 0:
            started.wait(1)
            time.sleep(0.05)
            return 0
        if game == 1:
            started.set()
            raise ValueError("later game failed first")
        return game

    outcomes = run_matchups(predict, [0, 1, 2], workers=3)

    assert outcomes[0].value == 0 and outcomes[0].error is None
    assert isinstance(outcomes[1].error, ValueError) and len(outcomes) == 2


def test_independent_items_all_run_when_not_stopping_on_error() -> None:
    def predict(game: int) -> int:
        if game == 1:
            raise ValueError("one team failed")
        return game

    outcomes = run_matchups(predict, [0, 1, 2, 3], workers=2, stop_on_error=False)

    assert [o.value for o in outcomes] == [0, None, 2, 3]
    assert isinstance(outcomes[1].error, ValueError)


def test_matchup_slots_cap_in_flight_work_and_count_acquisitions() -> None:
    budget = ExecutionBudget(ConcurrencyLimits(matchup_workers=2))
    run_matchups(lambda g: time.sleep(0.02), list(range(8)), workers=2, budget=budget)

    snapshot = budget.snapshot()
    assert snapshot.acquired["matchup"] == 8 and snapshot.peak_in_flight["matchup"] == 2


def test_ambient_budget_reaches_worker_threads_and_is_unset_by_default() -> None:
    assert active_budget() is None
    budget = ExecutionBudget(ConcurrencyLimits(provider_requests=1))

    def lookup(_: int) -> None:
        with ambient_provider_slot("dailyfaceoff"):
            time.sleep(0.02)

    with use_budget(budget):
        map_ordered(lookup, list(range(6)), workers=4)

    assert active_budget() is None
    assert budget.snapshot().peak_in_flight["provider:dailyfaceoff"] == 1
    assert budget.snapshot().acquired["provider:dailyfaceoff"] == 6


def test_load_once_cache_runs_each_loader_once_under_contention() -> None:
    cache: LoadOnceCache[str, int] = LoadOnceCache()
    loads: list[str] = []

    def load() -> int:
        loads.append("x")
        time.sleep(0.02)
        return 7

    values = map_ordered(lambda _: cache.get_or_load("day", load), list(range(6)), workers=4)

    assert [v.value for v in values] == [7] * 6 and loads == ["x"]
