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
* Leaf code that cannot be handed a budget (live lookups deep in a predictor) takes provider slots
  from the *ambient* budget installed with `use_budget`; it is a context variable that
  `map_ordered` propagates into its worker threads, and it is unset (no limits) by default.
* The budget is per process. Separate processes would each need an explicit share of the caps
  (their sum must not exceed the configured limits); cross-process write safety comes from
  `core.data.locks.file_lock`, not from the budget.
"""

from __future__ import annotations

import asyncio
import contextvars
import os
import threading
from collections import Counter
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import (
    AbstractAsyncContextManager,
    AbstractContextManager,
    asynccontextmanager,
    contextmanager,
    nullcontext,
)
from dataclasses import dataclass
from typing import Final, Generic, TypeVar

from sports_ml.core.errors import UserInputError

T = TypeVar("T")
R = TypeVar("R")

_ASYNC_POLL_SECONDS: Final[float] = 0.005
MAX_PROVIDER_REQUESTS: Final[int] = 4
MAX_MATCHUP_WORKERS: Final[int] = 4
MAX_SPORT_WORKERS: Final[int] = 4


def default_matchup_workers() -> int:
    """Default for `predict --max-concurrent-matchups`: up to four, never more than the CPUs."""
    return max(1, min(MAX_MATCHUP_WORKERS, os.cpu_count() or 1))


def default_sport_workers() -> int:
    """Default for `--max-concurrent-sports`: up to four, never more than the CPUs."""
    return max(1, min(MAX_SPORT_WORKERS, os.cpu_count() or 1))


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

    @property
    def matchup_workers(self) -> int:
        return self.limits.matchup_workers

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

    @asynccontextmanager
    async def provider_request_async(self, provider: str) -> AsyncIterator[None]:
        """`provider_request` for coroutines: waits without blocking the event loop.

        Each request in an async pool must hold its own slot, otherwise the pool would exceed the
        per-provider limit shared with other threads.
        """
        key = f"provider:{provider}"
        with self._lock:
            if key not in self._semaphores:
                self._semaphores[key] = threading.BoundedSemaphore(self.limits.provider_requests)
        semaphore = self._semaphores[key]
        while not semaphore.acquire(blocking=False):
            await asyncio.sleep(_ASYNC_POLL_SECONDS)
        self._enter(key)
        try:
            yield
        finally:
            self._exit(key, semaphore)

    @contextmanager
    def _slot(self, key: str) -> Iterator[None]:
        semaphore = self._semaphores[key]
        semaphore.acquire()
        self._enter(key)
        try:
            yield
        finally:
            self._exit(key, semaphore)

    def _enter(self, key: str) -> None:
        with self._lock:
            self._acquired[key] += 1
            self._in_flight[key] += 1
            self._peak[key] = max(self._peak[key], self._in_flight[key])

    def _exit(self, key: str, semaphore: threading.BoundedSemaphore) -> None:
        with self._lock:
            self._in_flight[key] -= 1
        semaphore.release()

    def snapshot(self) -> BudgetSnapshot:
        with self._lock:
            return BudgetSnapshot(dict(self._acquired), dict(self._peak))


def provider_slot(budget: ExecutionBudget | None, provider: str) -> AbstractContextManager[None]:
    """A provider request slot when a budget is active, else a no-op (legacy unmanaged path)."""
    return budget.provider_request(provider) if budget is not None else nullcontext()


def async_provider_slot(
    budget: ExecutionBudget | None, provider: str
) -> AbstractAsyncContextManager[None]:
    """Per-request slot for coroutines; a no-op without a budget (legacy unmanaged path)."""
    return budget.provider_request_async(provider) if budget is not None else nullcontext()


_AMBIENT_BUDGET: contextvars.ContextVar[ExecutionBudget | None] = contextvars.ContextVar(
    "sports_ml_ambient_budget", default=None
)


@contextmanager
def use_budget(budget: ExecutionBudget | None) -> Iterator[None]:
    """Install `budget` as the ambient budget for this context (and `map_ordered` workers)."""
    token = _AMBIENT_BUDGET.set(budget)
    try:
        yield
    finally:
        _AMBIENT_BUDGET.reset(token)


def active_budget() -> ExecutionBudget | None:
    return _AMBIENT_BUDGET.get()


def ambient_provider_slot(provider: str) -> AbstractContextManager[None]:
    """A `provider` request slot from the ambient budget; a no-op when none is installed."""
    return provider_slot(_AMBIENT_BUDGET.get(), provider)


def async_pool_size(default: int, budget: ExecutionBudget | None) -> int:
    """An async pool's concurrency: `default`, capped at the per-provider limit under a budget."""
    return default if budget is None else min(default, budget.limits.provider_requests)


def make_budget(limits: ConcurrencyLimits) -> ExecutionBudget | None:
    """The run's budget, or `None` for the sequential default so legacy pools stay untouched."""
    return None if limits.is_sequential else ExecutionBudget(limits)


@dataclass(frozen=True)
class Outcome(Generic[R]):
    """Result of one task: its value, or the exception it raised."""

    value: R | None = None
    error: Exception | None = None


def map_ordered(
    fn: Callable[[T], R],
    items: Sequence[T],
    *,
    workers: int,
    stop_on_error: bool = False,
) -> list[Outcome[R]]:
    """Apply `fn` to `items`, returning one `Outcome` per item in input order.

    `workers == 1` runs sequentially on the caller's thread. With `stop_on_error`, outcomes end at
    the first failure (later items are not started sequentially; pending ones are cancelled in
    parallel runs), mirroring a loop that raises on its first error. Workers only compute and
    return; the caller applies results to shared state in order.
    """
    if workers <= 1 or len(items) <= 1:
        outcomes: list[Outcome[R]] = []
        for item in items:
            try:
                outcomes.append(Outcome(value=fn(item)))
            except Exception as exc:
                outcomes.append(Outcome(error=exc))
                if stop_on_error:
                    break
        return outcomes

    outcomes = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        # Each task runs in a copy of the caller's context so the ambient budget carries over.
        futures = [pool.submit(contextvars.copy_context().run, fn, item) for item in items]
        for index, future in enumerate(futures):
            try:
                outcomes.append(Outcome(value=future.result()))
            except Exception as exc:
                outcomes.append(Outcome(error=exc))
                if stop_on_error:
                    for pending in futures[index + 1 :]:
                        pending.cancel()
                    break
    return outcomes


def prefetch(
    fn: Callable[[T], R],
    items: Sequence[T],
    *,
    workers: int,
    stop_on_error: bool = False,
) -> Callable[[T], R]:
    """Return a getter equivalent to `fn`, backed by concurrent pre-fetching when `workers > 1`.

    With one worker the getter *is* `fn`, so the caller's loop keeps its exact sequential
    interleaving and side effects. With more, each distinct item is computed once (duplicates
    never repeat a request); the getter returns the stored value or re-raises the stored error, so
    the caller's in-order loop applies results and handles failures exactly as before.
    """
    if workers <= 1:
        return fn
    distinct = list(dict.fromkeys(items))
    outcomes = dict(
        zip(
            distinct,
            map_ordered(fn, distinct, workers=workers, stop_on_error=stop_on_error),
            strict=False,
        )
    )

    def get(item: T) -> R:
        outcome = outcomes.get(item)
        if outcome is None:
            raise RuntimeError(f"{item!r} was not fetched after an earlier failure.")
        if outcome.error is not None:
            raise outcome.error
        return outcome.value  # type: ignore[return-value]

    return get


K = TypeVar("K")
V = TypeVar("V")


class LoadOnceCache(Generic[K, V]):
    """Thread-safe get-or-load cache: each key's loader runs at most once, under the lock."""

    def __init__(self) -> None:
        self._values: dict[K, V] = {}
        self._lock = threading.Lock()

    def get_or_load(self, key: K, loader: Callable[[], V]) -> V:
        with self._lock:
            if key not in self._values:
                self._values[key] = loader()
            return self._values[key]
