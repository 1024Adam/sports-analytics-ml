"""Opt-in concurrency limits and the shared execution budget (`core/data/concurrency.py`).

Nothing here starts workers. `ConcurrencyLimits` validates the caps up front (before any write)
and `ExecutionBudget` is the single object every pool in one run must draw from, so nested work
(sport workers -> matchup workers -> per-request fetches, plus the existing MLB/weather/odds pools)
can never exceed the configured totals.

Rules the budget relies on:

* Defaults are 1 everywhere, which selects the equivalent sequential path.
* Slot kinds are acquired in a fixed order: sport, then matchup, then provider request. Provider
  slots are *leaf* resources: they are held only around one request and never while waiting for
  another slot, so nested pools cannot deadlock on them.
* A pool that already exists (MLB boxscores, football weather, odds) must take a provider slot per
  request instead of sizing itself independently when it runs under a parallel budget.
* The budget is per process. Separate processes would each need an explicit share of the caps
  (their sum must not exceed the configured limits); cross-process write safety comes from
  `core.data.locks.file_lock`, not from the budget.
"""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Final

from sports_ml.core.errors import UserInputError

MAX_PROVIDER_REQUESTS: Final[int] = 4
MAX_MATCHUP_WORKERS: Final[int] = 4
MAX_SPORT_WORKERS: Final[int] = 2


def _check(name: str, value: int, cap: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise UserInputError(f"{name} must be an integer, got {value!r}.")
    if not 1 <= value <= cap:
        raise UserInputError(f"{name} must be between 1 and {cap}, got {value}.")
    return value


@dataclass(frozen=True)
class ConcurrencyLimits:
    """Validated worker caps; the default (all 1) is the sequential path."""

    provider_requests: int = 1
    matchup_workers: int = 1
    sport_workers: int = 1

    def __post_init__(self) -> None:
        _check("provider_requests", self.provider_requests, MAX_PROVIDER_REQUESTS)
        _check("matchup_workers", self.matchup_workers, MAX_MATCHUP_WORKERS)
        _check("sport_workers", self.sport_workers, MAX_SPORT_WORKERS)

    @property
    def is_sequential(self) -> bool:
        return self.provider_requests == self.matchup_workers == self.sport_workers == 1


@dataclass(frozen=True)
class BudgetSnapshot:
    """Telemetry for benchmarks: total acquisitions and peak simultaneous holders per resource."""

    acquired: dict[str, int]
    peak_in_flight: dict[str, int]


class ExecutionBudget:
    """Thread-safe slots shared by every pool in a run, with in-flight/request telemetry."""

    def __init__(self, limits: ConcurrencyLimits | None = None) -> None:
        self.limits = limits or ConcurrencyLimits()
        self._lock = threading.Lock()
        self._semaphores: dict[str, threading.BoundedSemaphore] = {
            "sport": threading.BoundedSemaphore(self.limits.sport_workers),
            "matchup": threading.BoundedSemaphore(self.limits.matchup_workers),
        }
        self._in_flight: Counter[str] = Counter()
        self._peak: Counter[str] = Counter()
        self._acquired: Counter[str] = Counter()

    @classmethod
    def sequential(cls) -> ExecutionBudget:
        return cls(ConcurrencyLimits())

    @contextmanager
    def sport_slot(self) -> Iterator[None]:
        with self._slot("sport"):
            yield

    @contextmanager
    def matchup_slot(self) -> Iterator[None]:
        with self._slot("matchup"):
            yield

    @contextmanager
    def provider_request(self, provider: str) -> Iterator[None]:
        """Hold one in-flight request slot for `provider` (cap is per provider, not global)."""
        key = f"provider:{provider}"
        with self._lock:
            if key not in self._semaphores:
                self._semaphores[key] = threading.BoundedSemaphore(self.limits.provider_requests)
        with self._slot(key):
            yield

    @contextmanager
    def _slot(self, key: str) -> Iterator[None]:
        semaphore = self._semaphores[key]
        semaphore.acquire()
        with self._lock:
            self._acquired[key] += 1
            self._in_flight[key] += 1
            self._peak[key] = max(self._peak[key], self._in_flight[key])
        try:
            yield
        finally:
            with self._lock:
                self._in_flight[key] -= 1
            semaphore.release()

    def snapshot(self) -> BudgetSnapshot:
        with self._lock:
            return BudgetSnapshot(dict(self._acquired), dict(self._peak))
