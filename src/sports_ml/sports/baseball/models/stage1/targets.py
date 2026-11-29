"""Outcome-target extraction for the baseball Stage 1 model (`models/stage1/targets.py`)."""

from __future__ import annotations

import numpy as np
import polars as pl
from numpy.typing import NDArray


def extract_target_binary(df: pl.DataFrame) -> NDArray[np.int64]:
    """Home-win indicator from `home_win` or `(home_runs, away_runs)`."""
    if "home_win" in df.columns and df["home_win"].null_count() == 0:
        return np.asarray(df["home_win"].cast(pl.Int64).to_numpy(), dtype=np.int64)
    if {"home_runs", "away_runs"}.issubset(df.columns):
        hr = np.asarray(df["home_runs"].cast(pl.Int64).to_numpy(), dtype=np.int64)
        ar = np.asarray(df["away_runs"].cast(pl.Int64).to_numpy(), dtype=np.int64)
        return (hr > ar).astype(np.int64)
    raise ValueError("DataFrame must contain 'home_win' or ('home_runs', 'away_runs').")


def extract_target_1x2(df: pl.DataFrame) -> NDArray[np.int64]:
    """`0 = home, 1 = draw, 2 = away` from `outcome_1x2` or `(home_runs, away_runs)`."""
    if "outcome_1x2" in df.columns and df["outcome_1x2"].null_count() == 0:
        return np.asarray(df["outcome_1x2"].cast(pl.Int64).to_numpy(), dtype=np.int64)
    if {"home_runs", "away_runs"}.issubset(df.columns):
        hr = np.asarray(df["home_runs"].cast(pl.Int64).to_numpy(), dtype=np.int64)
        ar = np.asarray(df["away_runs"].cast(pl.Int64).to_numpy(), dtype=np.int64)
        return np.where(hr > ar, 0, np.where(hr == ar, 1, 2)).astype(np.int64)
    raise ValueError("DataFrame must contain 'outcome_1x2' or ('home_runs', 'away_runs').")
