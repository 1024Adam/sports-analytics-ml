"""Concurrency limits validation and the shared execution budget."""

from __future__ import annotations

import threading
import time

import pytest

from sports_ml.core.data.concurrency import (
    MAX_MATCHUP_WORKERS,
    MAX_PROVIDER_REQUESTS,
    MAX_SPORT_WORKERS,
    ConcurrencyLimits,
    ExecutionBudget,
    make_budget,
    map_ordered,
    prefetch,
)
from sports_ml.core.errors import UserInputError


def test_defaults_are_sequential() -> None:
    limits = ConcurrencyLimits()
    assert limits.is_sequential
    assert ExecutionBudget.sequential().limits == limits


def test_caps_are_accepted_and_not_sequential() -> None:
    limits = ConcurrencyLimits(MAX_PROVIDER_REQUESTS, MAX_MATCHUP_WORKERS, MAX_SPORT_WORKERS)
    assert not limits.is_sequential


@pytest.mark.parametrize(
    "kwargs",
    [
        {"provider_requests": 0},
        {"provider_requests": MAX_PROVIDER_REQUESTS + 1},
        {"matchup_workers": -1},
        {"matchup_workers": MAX_MATCHUP_WORKERS + 1},
        {"sport_workers": MAX_SPORT_WORKERS + 1},
        {"sport_workers": True},
        {"provider_requests": 2.5},
    ],
)
def test_invalid_limits_are_rejected_visibly(kwargs: dict[str, object]) -> None:
    with pytest.raises(UserInputError, match="must be"):
        ConcurrencyLimits(**kwargs)  # type: ignore[arg-type]


def _run_threads(budget: ExecutionBudget, provider: str, workers: int) -> None:
    def work() -> None:
        with budget.provider_request(provider):
            time.sleep(0.05)

    threads = [threading.Thread(target=work) for _ in range(workers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


def test_provider_cap_is_enforced_across_all_callers() -> None:
    budget = ExecutionBudget(ConcurrencyLimits(provider_requests=2))
    _run_threads(budget, "nhl", 8)

    snapshot = budget.snapshot()
    assert snapshot.acquired["provider:nhl"] == 8
    assert snapshot.peak_in_flight["provider:nhl"] == 2


def test_provider_caps_are_independent() -> None:
    budget = ExecutionBudget(ConcurrencyLimits(provider_requests=1))
    first = threading.Thread(target=_run_threads, args=(budget, "nhl", 3))
    second = threading.Thread(target=_run_threads, args=(budget, "fpl", 3))
    first.start()
    second.start()
    first.join()
    second.join()

    peaks = budget.snapshot().peak_in_flight
    assert peaks["provider:nhl"] == 1
    assert peaks["provider:fpl"] == 1


def test_sequential_budget_never_overlaps() -> None:
    budget = ExecutionBudget.sequential()
    _run_threads(budget, "nhl", 5)
    assert budget.snapshot().peak_in_flight["provider:nhl"] == 1


def test_nested_slots_release_after_an_error() -> None:
    budget = ExecutionBudget(ConcurrencyLimits(matchup_workers=1, sport_workers=1))
    with (
        pytest.raises(RuntimeError),
        budget.sport_slot(),
        budget.matchup_slot(),
        budget.provider_request("nhl"),
    ):
        raise RuntimeError("boom")

    with budget.sport_slot(), budget.matchup_slot(), budget.provider_request("nhl"):
        pass
    assert budget.snapshot().acquired["sport"] == 2


def _double(value: int) -> int:
    if value == 3:
        raise ValueError("three")
    return value * 2


@pytest.mark.parametrize("workers", [1, 4])
def test_map_ordered_returns_outcomes_in_input_order(workers: int) -> None:
    outcomes = map_ordered(_double, [1, 2, 3, 4, 5], workers=workers)

    assert [o.value for o in outcomes] == [2, 4, None, 8, 10]
    assert isinstance(outcomes[2].error, ValueError)


@pytest.mark.parametrize("workers", [1, 4])
def test_map_ordered_stop_on_error_ends_at_the_first_failure(workers: int) -> None:
    outcomes = map_ordered(_double, [1, 2, 3, 4, 5], workers=workers, stop_on_error=True)

    assert [o.value for o in outcomes[:2]] == [2, 4]
    assert len(outcomes) == 3 and isinstance(outcomes[2].error, ValueError)


def test_prefetch_with_one_worker_is_the_function_itself() -> None:
    assert prefetch(_double, [1, 2], workers=1) is _double


def test_prefetch_computes_each_distinct_item_once_and_replays_errors() -> None:
    calls: list[int] = []

    def fn(value: int) -> int:
        calls.append(value)
        return _double(value)

    get = prefetch(fn, [1, 2, 2, 3, 1], workers=3)

    assert sorted(calls) == [1, 2, 3]
    assert [get(1), get(2), get(2), get(1)] == [2, 4, 4, 2]
    with pytest.raises(ValueError, match="three"):
        get(3)


def test_make_budget_is_none_for_the_sequential_default() -> None:
    assert make_budget(ConcurrencyLimits()) is None
    assert make_budget(ConcurrencyLimits(provider_requests=2)) is not None
