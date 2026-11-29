"""Cross-process protection for cache and prediction-ledger writes."""

from __future__ import annotations

import multiprocessing
from collections.abc import Callable
from pathlib import Path

import polars as pl
import pytest

from sports_ml.core.data.cache import read_cached_json, write_cached_json
from sports_ml.core.data.locks import FileLockTimeoutError, file_lock
from sports_ml.core.modeling.predictor import append_ledger_row


def _write_cache(path: str, value: int) -> None:
    write_cached_json(Path(path), {"writer": value})


def _append_ledger(path: str, value: int) -> None:
    append_ledger_row(Path(path), pl.DataFrame({"writer": [value]}))


def _run_processes(target: Callable[[str, int], None], args: list[tuple[str, int]]) -> None:
    context = multiprocessing.get_context("spawn")
    processes = [context.Process(target=target, args=arg) for arg in args]
    for process in processes:
        process.start()
    try:
        for process in processes:
            process.join(timeout=30)
            assert not process.is_alive(), "writer process did not finish"
            assert process.exitcode == 0
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)


def test_concurrent_cache_writes_do_not_collide(tmp_path: Path) -> None:
    target = tmp_path / "source.json.gz"
    _run_processes(_write_cache, [(str(target), value) for value in range(6)])

    assert read_cached_json(target) in [{"writer": value} for value in range(6)]
    assert not list(tmp_path.glob(".source.json.gz.*.tmp"))


def test_concurrent_ledger_appends_preserve_every_row(tmp_path: Path) -> None:
    target = tmp_path / "predictions.parquet"
    _run_processes(_append_ledger, [(str(target), value) for value in range(6)])

    result = pl.read_parquet(target)
    assert sorted(result["writer"].to_list()) == list(range(6))
    assert not list(tmp_path.glob(".predictions.parquet.*.tmp"))


def test_lock_is_released_when_operation_raises(tmp_path: Path) -> None:
    target = tmp_path / "resource"
    with pytest.raises(RuntimeError, match="failed while locked"), file_lock(target):
        raise RuntimeError("failed while locked")

    with file_lock(target, timeout=0):
        pass


def test_lock_timeout_is_reported(tmp_path: Path) -> None:
    target = tmp_path / "resource"
    with (
        file_lock(target),
        pytest.raises(FileLockTimeoutError, match="Timed out"),
        file_lock(target, timeout=0),
    ):
        pytest.fail("contended lock unexpectedly acquired")
