"""Run-scoped, read-only prediction inputs (`core/modeling/context.py`).

A `PredictionContext` builds a sport's expensive pre-game inputs (Gold feature frames and the
Silver tables they derive from) once per invocation and hands the same immutable frames to every
matchup. The value is a pure function of on-disk Silver/raw files, so the context records those
files' signature at build time and rebuilds when any of them changes. It never holds live
lineup/goalie status, market odds or kickoff decisions; those are resolved per game.
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Generic, TypeVar

T = TypeVar("T")

FileSignature = tuple[str, int | None, int | None, str | None]
InputSignature = tuple[FileSignature, ...]


def input_signature(paths: Iterable[Path]) -> InputSignature:
    """Stable `(path, mtime_ns, size, sha256)` tuple per path (`None` fields for missing)."""
    signature: list[FileSignature] = []
    for path in sorted({Path(p) for p in paths}, key=str):
        try:
            st = path.stat()
            digest = hashlib.sha256()
            with path.open("rb") as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
        except FileNotFoundError:
            signature.append((str(path), None, None, None))
        else:
            signature.append((str(path), st.st_mtime_ns, st.st_size, digest.hexdigest()))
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
            for _ in range(3):
                before = input_signature(self._inputs())
                if self._value is not None and before == self._signature:
                    return self._value
                self._value = self._build()
                after = input_signature(self._inputs())
                if before != after:
                    self._value = None
                    self._signature = None
                    continue
                self._signature = before
                self.builds += 1
                return self._value
            raise RuntimeError(
                "Prediction inputs changed repeatedly while feature inputs were built"
            )

    def invalidate(self) -> None:
        """Drop the cached value so the next `get` rebuilds it."""
        with self._lock:
            self._value = None
            self._signature = None
