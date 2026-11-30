"""Cross-process safety for Silver/Gold table writes (`core/data/tables.py`)."""

from __future__ import annotations

import multiprocessing
from collections.abc import Callable
from pathlib import Path

import polars as pl
import pytest

from sports_ml.core.data.locks import file_lock
from sports_ml.core.data.tables import (
    locked_table_update,
    write_gold_tables,
    write_parquet_atomic,
)
from sports_ml.sports.football.ingestion.reconciler.reconciler import FootballSilverReconciler

_SCHEMA: dict[str, pl.DataType] = {"writer": pl.Int64()}


class _Table:
    def __init__(self, path: Path) -> None:
        self.path = path

    @locked_table_update("path")
    def append(self, value: int, *, persist: bool = True) -> None:
        existing = (
            pl.read_parquet(self.path) if self.path.exists() else pl.DataFrame(schema=_SCHEMA)
        )
        merged = pl.concat([existing, pl.DataFrame({"writer": [value]}, schema=_SCHEMA)])
        if persist:
            write_parquet_atomic(merged, self.path)


def _decorated_append(path: str, value: int) -> None:
    _Table(Path(path)).append(value)


def _football_upsert(path: str, value: int) -> None:
    FootballSilverReconciler._upsert(
        Path(path),
        pl.DataFrame({"writer": [value]}),
        schema=_SCHEMA,
        unique_keys=["writer"],
        sort_keys=["writer"],
        persist=True,
    )


def _run_processes(target: Callable[[str, int], None], path: Path, count: int = 6) -> None:
    context = multiprocessing.get_context("spawn")
    processes = [context.Process(target=target, args=(str(path), n)) for n in range(count)]
    for process in processes:
        process.start()
    try:
        for process in processes:
            process.join(timeout=60)
            assert not process.is_alive(), "writer process did not finish"
            assert process.exitcode == 0
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)


def test_concurrent_decorated_updates_lose_no_rows(tmp_path: Path) -> None:
    path = tmp_path / "games.parquet"
    _run_processes(_decorated_append, path)

    assert sorted(pl.read_parquet(path)["writer"].to_list()) == list(range(6))
    assert not list(tmp_path.glob(".games.parquet.*.tmp"))


def test_concurrent_reconciler_upserts_lose_no_rows(tmp_path: Path) -> None:
    path = tmp_path / "games.parquet"
    _run_processes(_football_upsert, path)

    assert pl.read_parquet(path)["writer"].to_list() == list(range(6))


def test_dry_run_takes_no_lock_and_writes_nothing(tmp_path: Path) -> None:
    table = _Table(tmp_path / "games.parquet")
    with file_lock(table.path):
        table.append(1, persist=False)

    assert not table.path.exists()


def test_failed_atomic_write_preserves_prior_table_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "t.parquet"
    write_parquet_atomic(pl.DataFrame({"a": [1]}), path)

    def boom(self: pl.DataFrame, *args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(pl.DataFrame, "write_parquet", boom)
    with pytest.raises(OSError, match="disk full"):
        write_parquet_atomic(pl.DataFrame({"a": [2]}), path)
    monkeypatch.undo()

    assert pl.read_parquet(path)["a"].to_list() == [1]
    assert not list(tmp_path.glob(".t.parquet.*.tmp"))


def test_gold_tables_are_written_together_and_atomically(tmp_path: Path) -> None:
    gold = tmp_path / "gold" / "hockey"
    write_gold_tables(gold, {"stage1.parquet": pl.DataFrame({"a": [1]})})
    write_gold_tables(
        gold,
        {"stage1.parquet": pl.DataFrame({"a": [2]}), "stage2.parquet": pl.DataFrame({"b": [3]})},
    )

    assert pl.read_parquet(gold / "stage1.parquet")["a"].to_list() == [2]
    assert pl.read_parquet(gold / "stage2.parquet")["b"].to_list() == [3]
    assert not list(gold.glob("*.tmp"))
