"""Deterministic digests for golden (before/after-refactor) regression tests.

Usage: build deterministic synthetic input, call the function under test, and compare
`digest(result)` with a constant recorded from the *unmodified* implementation. Floats are
rounded to 9 decimals so harmless last-bit noise does not flip the digest; any real change in
values, row/column order, dtypes' string form, or nulls does.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
from datetime import date, datetime
from typing import Any

import polars as pl

_DECIMALS = 9


def _canon(value: Any) -> Any:
    if isinstance(value, pl.DataFrame):
        return {
            "columns": [(name, str(dtype)) for name, dtype in value.schema.items()],
            "rows": [_canon(list(row)) for row in value.iter_rows()],
        }
    if isinstance(value, pl.Series):
        return _canon(value.to_frame())
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _canon(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(k): _canon(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, list | tuple):
        return [_canon(v) for v in value]
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        return round(value, _DECIMALS)
    if isinstance(value, datetime | date):
        return value.isoformat()
    if hasattr(value, "tolist"):  # numpy scalars / arrays
        return _canon(value.tolist())
    return value


def digest(value: Any) -> str:
    """Short stable SHA-256 of a frame, dataclass, container, or scalar (first 16 hex chars)."""
    return hashlib.sha256(repr(_canon(value)).encode()).hexdigest()[:16]
