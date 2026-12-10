"""Prediction-ledger appends and ordered, deferred writes for concurrent matchups.

`append_ledger_row` is the only function that writes a sport's prediction ledger. Matchups that
run in worker threads must not write it themselves (row order would follow thread timing and a
failing game could leave its earlier rows behind out of order). Instead each task runs inside
`capture_ledger_writes`, which turns every `append_ledger_row` call in that task into a recorded
`LedgerWrite`; the coordinator then replays those writes serially, in the original matchup order,
and stops at the first failure exactly as the sequential loop would have.
"""

from __future__ import annotations

import contextvars
import os
import tempfile
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Generic, Literal, TypeVar

import polars as pl

from sports_ml.core.data.concurrency import ExecutionBudget, map_ordered
from sports_ml.core.data.locks import file_lock

T = TypeVar("T")
R = TypeVar("R")

LedgerHow = Literal["diagonal", "diagonal_relaxed"]


@dataclass(frozen=True)
class LedgerWrite:
    """One captured `append_ledger_row` call."""

    ledger_path: Path
    new_rows: pl.DataFrame
    how: LedgerHow
    dedupe_subset: list[str] | None


_CAPTURE: contextvars.ContextVar[list[LedgerWrite] | None] = contextvars.ContextVar(
    "sports_ml_ledger_capture", default=None
)


class LedgerWriteRefused(RuntimeError):
    """Raised by a `ledger_write_guard` check to abort a write after the ledger lock is held."""


_GUARD: contextvars.ContextVar[Callable[[], None] | None] = contextvars.ContextVar(
    "sports_ml_ledger_guard", default=None
)


@contextmanager
def ledger_write_guard(check: Callable[[], None]) -> Iterator[None]:
    """Run `check` after each append has acquired its ledger lock and before it writes.

    `check` raises `LedgerWriteRefused` to abort the append. Verifying outside the lock is not
    enough: waiting for the lock can outlast the condition that was verified.
    """
    token = _GUARD.set(check)
    try:
        yield
    finally:
        _GUARD.reset(token)


@contextmanager
def capture_ledger_writes() -> Iterator[list[LedgerWrite]]:
    """Record (instead of performing) every ledger append made inside the block, in call order."""
    writes: list[LedgerWrite] = []
    token = _CAPTURE.set(writes)
    try:
        yield writes
    finally:
        _CAPTURE.reset(token)


def append_ledger_row(
    ledger_path: Path,
    new_rows: pl.DataFrame,
    *,
    how: LedgerHow = "diagonal_relaxed",
    dedupe_subset: list[str] | None = None,
) -> None:
    """Append `new_rows` to the zstd Parquet ledger at `ledger_path` (created if missing).

    Existing columns are aligned with `how`; `dedupe_subset` keeps only the last row per key.
    Inside `capture_ledger_writes` the call is recorded instead of performed.
    """
    captured = _CAPTURE.get()
    if captured is not None:
        captured.append(LedgerWrite(ledger_path, new_rows, how, dedupe_subset))
        return

    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(ledger_path):
        guard = _GUARD.get()
        if guard is not None:
            guard()
        if ledger_path.exists():
            existing = pl.read_parquet(ledger_path)
            combined = pl.concat([existing, new_rows], how=how)
            if dedupe_subset is not None:
                combined = combined.unique(subset=dedupe_subset, keep="last", maintain_order=True)
        else:
            combined = new_rows

        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{ledger_path.name}.", suffix=".tmp", dir=ledger_path.parent
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            combined.write_parquet(tmp_path, compression="zstd")
            os.replace(tmp_path, ledger_path)
        finally:
            tmp_path.unlink(missing_ok=True)


def replay_ledger_writes(writes: Sequence[LedgerWrite]) -> None:
    """Perform captured writes in order (or re-capture them when inside an outer capture)."""
    for write in writes:
        append_ledger_row(
            write.ledger_path, write.new_rows, how=write.how, dedupe_subset=write.dedupe_subset
        )


def select_team_games(
    joined: pl.DataFrame,
    *,
    team: str | None,
    last_games: int | None,
    date_col: str,
    home_col: str,
    away_col: str,
    sort_cols: tuple[str, ...] = (),
) -> pl.DataFrame:
    """Filter a joined, already-eligible ledger and select deterministic recent rows."""
    selected = joined
    if team is not None:
        selected = selected.filter((pl.col(home_col) == team) | (pl.col(away_col) == team))
    if selected.is_empty():
        return selected
    if last_games is not None:
        keys = [date_col]
        for col in sort_cols:
            if col in selected.columns and col not in keys:
                keys.append(col)
        selected = (
            selected.sort(keys, descending=[True] * len(keys))
            .head(last_games)
            .sort(keys, descending=[False] * len(keys))
        )
    return selected


@dataclass
class MatchupOutcome(Generic[R]):
    """What one matchup task produced: its value or error, plus the ledger writes it attempted."""

    value: R | None = None
    error: Exception | None = None
    writes: list[LedgerWrite] = field(default_factory=list)


def run_matchups(
    fn: Callable[[T], R],
    items: Sequence[T],
    *,
    workers: int,
    budget: ExecutionBudget | None = None,
    stop_on_error: bool = True,
) -> list[MatchupOutcome[R]]:
    """Run `fn` over `items` on up to `workers` threads; outcomes are in input order.

    Each task's ledger writes are captured, not performed. Outcomes stop at the first failure
    (later tasks are skipped or discarded), mirroring a loop that raises on its first error, so a
    caller replaying `outcome.writes` in order and raising `outcome.error` reproduces the
    sequential side effects. With `stop_on_error=False` every task runs and every outcome is
    returned (independent items, such as separate watched teams). With one worker the tasks run
    on the caller's thread.
    """
    lock = threading.Lock()
    first_failure = len(items)  # lowest index known to have failed

    def task(indexed: tuple[int, T]) -> MatchupOutcome[R]:
        nonlocal first_failure
        index, item = indexed
        if stop_on_error and index > first_failure:  # an earlier failure already ends the run
            return MatchupOutcome()
        slot = budget.matchup_slot() if budget is not None else nullcontext()
        with slot, capture_ledger_writes() as writes:
            try:
                return MatchupOutcome(value=fn(item), writes=writes)
            except Exception as exc:
                with lock:
                    first_failure = min(first_failure, index)
                return MatchupOutcome(error=exc, writes=writes)

    outcomes: list[MatchupOutcome[R]] = []
    for result in map_ordered(task, list(enumerate(items)), workers=workers):
        assert result.value is not None  # `task` never raises
        outcomes.append(result.value)
        if stop_on_error and result.value.error is not None:
            break
    return outcomes
