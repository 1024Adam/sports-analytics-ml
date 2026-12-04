"""Safe writes for Silver and Gold Parquet tables shared by overlapping invocations.

Two hazards are covered separately:

* torn reads: tables are written to a sibling temporary file and atomically renamed into place;
* lost updates: read-modify-write upserts hold a per-table `file_lock` from the read through the
  rename (`locked_table_update`). Locks are per table and never nested, so there is no lock
  ordering to get wrong. A lock that cannot be acquired raises `FileLockTimeoutError`.
"""

from __future__ import annotations

import functools
import os
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, TypeVar

import polars as pl

from sports_ml.core.data.locks import file_lock

F = TypeVar("F", bound=Callable[..., Any])


def write_parquet_atomic(frame: pl.DataFrame, path: Path, *, compression: str = "zstd") -> None:
    """Write `frame` to a sibling temporary file and `os.replace` it onto `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        frame.write_parquet(tmp_path, compression=compression)  # type: ignore[arg-type]
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def write_text_atomic(path: Path, text: str, *, encoding: str = "utf-8") -> None:
    """Write text to a sibling temporary file and atomically replace `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding) as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def write_gold_tables(directory: Path, tables: Mapping[str, pl.DataFrame]) -> None:
    """Atomically write Gold tables under one lock so concurrent builds never interleave."""
    directory.mkdir(parents=True, exist_ok=True)
    with file_lock(directory):
        for name, frame in tables.items():
            write_parquet_atomic(frame, directory / name)


def locked_table_update(path_attr: str) -> Callable[[F], F]:
    """Hold the lock for `getattr(self, path_attr)` across a reconciler's read-modify-write.

    Applied to methods taking a keyword-only `persist` flag (default `True`); a dry run
    (`persist=False`) writes nothing and so takes no lock.
    """

    def decorator(method: F) -> F:
        @functools.wraps(method)
        def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            if not kwargs.get("persist", True):
                return method(self, *args, **kwargs)
            with file_lock(getattr(self, path_attr)):
                return method(self, *args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorator
