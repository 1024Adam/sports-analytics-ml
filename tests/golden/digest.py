"""Deterministic digests for golden (before/after-refactor) regression tests.

Usage: build deterministic synthetic input, call the function under test, and compare
`digest(result)` with a constant recorded from the *unmodified* implementation. Floats are
rounded to 9 decimals by default so harmless last-bit noise does not flip the digest; callers
may choose a coarser tolerance for CPU-sensitive model snapshots. Row/column order, dtypes,
nulls, and non-float values remain exact.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
from datetime import date, datetime
from typing import Any

import polars as pl

_DECIMALS = 9


def _canon(value: Any, *, decimals: int) -> Any:
    if isinstance(value, pl.DataFrame):
        return {
            "columns": [(name, str(dtype)) for name, dtype in value.schema.items()],
            "rows": [_canon(list(row), decimals=decimals) for row in value.iter_rows()],
        }
    if isinstance(value, pl.Series):
        return _canon(value.to_frame(), decimals=decimals)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            f.name: _canon(getattr(value, f.name), decimals=decimals)
            for f in dataclasses.fields(value)
        }
    if isinstance(value, dict):
        return {
            str(k): _canon(v, decimals=decimals)
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(value, list | tuple):
        return [_canon(v, decimals=decimals) for v in value]
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        return round(value, decimals)
    if isinstance(value, datetime | date):
        return value.isoformat()
    if hasattr(value, "tolist"):  # numpy scalars / arrays
        return _canon(value.tolist(), decimals=decimals)
    return value


def digest(value: Any, *, decimals: int = _DECIMALS) -> str:
    """Short stable SHA-256 of a frame, dataclass, container, or scalar (first 16 hex chars)."""
    return hashlib.sha256(repr(_canon(value, decimals=decimals)).encode()).hexdigest()[:16]
