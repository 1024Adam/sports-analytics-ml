"""Small NumPy extraction helpers shared by the baseball models (`models/arrays.py`)."""

from __future__ import annotations

import numpy as np
import polars as pl
from numpy.typing import NDArray


def float_column(df: pl.DataFrame, name: str, default: float) -> NDArray[np.float64]:
    """`name` as float64 with nulls filled by `default`; a constant `default` vector if absent."""
    if name in df.columns:
        return np.asarray(
            df[name].cast(pl.Float64).fill_null(default).to_numpy(),
            dtype=np.float64,
        )
    return np.full(df.height, default, dtype=np.float64)
