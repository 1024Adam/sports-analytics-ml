"""Sport-agnostic Polars/NumPy frame and timestamp helpers (`core/data/frames.py`)."""

from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np
import polars as pl
from numpy.typing import NDArray


def cast_to_schema(df: pl.DataFrame, schema: dict[str, pl.DataType]) -> pl.DataFrame:
    """Project `df` onto `schema`, casting present columns and null-filling missing ones."""
    if df.is_empty():
        return pl.DataFrame(schema=schema)
    exprs = [
        pl.col(col).cast(dtype) if col in df.columns else pl.lit(None, dtype=dtype).alias(col)
        for col, dtype in schema.items()
    ]
    return df.select(exprs)


def safe_ratio(num: pl.Expr, den: pl.Expr) -> pl.Expr:
    """Return `num / den`, yielding null where `den <= 0`."""
    return num / pl.when(den > 0.0).then(den).otherwise(None)


def safe_div(num: NDArray[np.float64], den: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return elementwise `num / den`, yielding `0.0` where `den <= 1e-12`."""
    return np.divide(num, den, out=np.zeros_like(num), where=den > 1e-12)


def float_column(df: pl.DataFrame, name: str, default: float) -> NDArray[np.float64]:
    """`name` as float64 with nulls filled by `default`; a constant `default` vector if absent."""
    if name in df.columns:
        return np.asarray(
            df[name].cast(pl.Float64).fill_null(default).to_numpy(),
            dtype=np.float64,
        )
    return np.full(df.height, default, dtype=np.float64)


def to_utc(value: datetime) -> datetime:
    """Coerce `value` to UTC, treating naive datetimes as already UTC."""
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def parse_utc_timestamp(
    ts_str: str | None, fallback_date: date, *, fallback_hour_utc: int
) -> datetime:
    """Parse an ISO-8601 timestamp to UTC, else `fallback_date` at `fallback_hour_utc:00` UTC."""
    if ts_str:
        cleaned = ts_str.strip().replace("Z", "+00:00")
        try:
            return to_utc(datetime.fromisoformat(cleaned))
        except ValueError:
            pass
    return datetime(
        fallback_date.year, fallback_date.month, fallback_date.day, fallback_hour_utc, tzinfo=UTC
    )
