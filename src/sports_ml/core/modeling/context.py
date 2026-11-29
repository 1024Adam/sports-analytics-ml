"""Run-scoped, read-only prediction inputs (`core/modeling/context.py`).

A `PredictionContext` builds a sport's expensive pre-game inputs (Gold feature frames and the
Silver tables they derive from) once per invocation and hands the same immutable frames to every
matchup. The value is a pure function of on-disk Silver/raw files, so the context records those
files' signature at build time and rebuilds when any of them changes. It never holds live
lineup/goalie status, market odds or kickoff decisions; those are resolved per game.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Generic, TypeVar

T = TypeVar("T")

FileSignature = tuple[str, int | None, int | None]
InputSignature = tuple[FileSignature, ...]


def input_signature(paths: Iterable[Path]) -> InputSignature:
    """Stable `(path, mtime_ns, size)` tuple per path (`None` fields for a missing file)."""
    signature: list[FileSignature] = []
    for path in sorted({Path(p) for p in paths}, key=str):
        try:
            st = path.stat()
        except FileNotFoundError:
            signature.append((str(path), None, None))
        else:
            signature.append((str(path), st.st_mtime_ns, st.st_size))
    return tuple(signature)


def silver_parquet_inputs(silver_dir: Path) -> list[Path]:
    """Every Silver Parquet table directly under a sport's Silver directory."""
    return sorted(silver_dir.glob("*.parquet")) if silver_dir.exists() else []


class PredictionContext(Generic[T]):
    """Lazily built value reused until one of its input files changes.

    `build` is invoked under a lock, so concurrent callers share a single build. `builds` counts
    how many times the value was (re)built, which lets tests assert one shared build per run.
    """

    def __init__(self, build: Callable[[], T], inputs: Callable[[], Iterable[Path]]) -> None:
        self._build = build
        self._inputs = inputs
        self._lock = threading.RLock()
        self._value: T | None = None
        self._signature: InputSignature | None = None
        self.builds = 0

    def get(self) -> T:
        """Return the cached value, rebuilding it first if any input file changed."""
        with self._lock:
            signature = input_signature(self._inputs())
            if self._value is None or signature != self._signature:
                # Sign before building: a file replaced mid-build forces a rebuild on next use.
                self._value = self._build()
                self._signature = signature
                self.builds += 1
            return self._value

    def invalidate(self) -> None:
        """Drop the cached value so the next `get` rebuilds it."""
        with self._lock:
            self._value = None
            self._signature = None
