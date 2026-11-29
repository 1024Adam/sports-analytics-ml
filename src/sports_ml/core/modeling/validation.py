"""Walk-forward validator, fold boundary audits, and Stage 1 splits (`core/modeling/validation.py`).

Guarantees chronological separation (`max(train_time) < min(val_time)`) with
zero same-timestamp leakage across splits.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import polars as pl

from sports_ml.core.features.temporal import sort_events_chronologically


@dataclass(frozen=True)
class FoldBoundaryAudit:
    """Chronological boundary audit for a single walk-forward backtest fold."""

    fold_index: int
    gbdt_train_max_time: datetime
    calibrator_min_time: datetime
    calibrator_max_time: datetime
    val_min_time: datetime
    val_max_time: datetime


@dataclass(frozen=True)
class WalkForwardSplit:
    """A single chronological train/validation fold."""

    fold_index: int
    train_df: pl.DataFrame
    val_df: pl.DataFrame


class WalkForwardValidator:
    """Expanding or sliding window chronological cross-validator grouped by event timestamp."""

    def __init__(
        self,
        n_splits: int = 3,
        expanding: bool = True,
        timestamp_col: str = "start_time_utc",
        min_train_groups: int = 1,
        sliding_train_groups: int | None = None,
    ) -> None:
        if n_splits < 1:
            raise ValueError(f"n_splits must be >= 1, got {n_splits}.")
        if min_train_groups < 1:
            raise ValueError(f"min_train_groups must be >= 1, got {min_train_groups}.")
        self.n_splits = n_splits
        self.expanding = expanding
        self.timestamp_col = timestamp_col
        self.min_train_groups = min_train_groups
        self.sliding_train_groups = sliding_train_groups

    def split(self, df: pl.DataFrame) -> list[WalkForwardSplit]:
        """Generate chronological train/validation splits with strict temporal separation."""
        sorted_df = sort_events_chronologically(df)
        unique_times = sorted_df[self.timestamp_col].unique().sort().to_list()
        n_times = len(unique_times)

        if n_times < self.min_train_groups + self.n_splits:
            raise ValueError(
                f"Insufficient unique timestamps ({n_times}) for n_splits={self.n_splits} "
                f"and min_train_groups={self.min_train_groups}."
            )

        val_group_size = max(1, (n_times - self.min_train_groups) // self.n_splits)
        initial_train_groups = n_times - val_group_size * self.n_splits
        sliding_width = self.sliding_train_groups or initial_train_groups

        splits: list[WalkForwardSplit] = []
        for fold_idx in range(self.n_splits):
            val_start_idx = initial_train_groups + fold_idx * val_group_size
            val_end_idx = (
                n_times if fold_idx == self.n_splits - 1 else val_start_idx + val_group_size
            )
            train_start_idx = 0 if self.expanding else max(0, val_start_idx - sliding_width)

            train_min_time = unique_times[train_start_idx]
            train_max_time = unique_times[val_start_idx - 1]
            val_min_time = unique_times[val_start_idx]
            val_max_time = unique_times[val_end_idx - 1]

            train_fold = sorted_df.filter(
                (pl.col(self.timestamp_col) >= train_min_time)
                & (pl.col(self.timestamp_col) <= train_max_time)
            )
            val_fold = sorted_df.filter(
                (pl.col(self.timestamp_col) >= val_min_time)
                & (pl.col(self.timestamp_col) <= val_max_time)
            )

            splits.append(
                WalkForwardSplit(
                    fold_index=fold_idx,
                    train_df=train_fold,
                    val_df=val_fold,
                )
            )

        return splits


def split_fit_and_calibration(
    train_df: pl.DataFrame, val_df: pl.DataFrame | None
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Resolve the GBDT training frame and the strictly later calibration frame.

    Without `val_df`, the chronologically sorted `train_df` is cut at 80% of its unique
    `start_time_utc` values (or 80% of rows when fewer than 4 timestamps exist). With `val_df`,
    its earliest timestamp must be strictly after the latest training timestamp.
    """
    if val_df is None:
        sorted_all = sort_events_chronologically(train_df)
        unique_ts = sorted_all["start_time_utc"].unique().sort().to_list()
        if len(unique_ts) >= 4:
            split_idx = max(1, int(len(unique_ts) * 0.8))
            cutoff_ts = unique_ts[split_idx]
            gbdt_train_df = sorted_all.filter(pl.col("start_time_utc") < cutoff_ts)
            cal_val_df = sorted_all.filter(pl.col("start_time_utc") >= cutoff_ts)
        else:
            split_row = max(1, int(sorted_all.height * 0.8))
            gbdt_train_df = sorted_all.slice(0, split_row)
            cal_val_df = sorted_all.slice(split_row)
    else:
        if val_df.is_empty():
            raise ValueError("val_df cannot be empty when explicitly provided.")
        if "start_time_utc" in train_df.columns and "start_time_utc" in val_df.columns:
            max_train_ts = train_df["start_time_utc"].max()
            min_val_ts = val_df["start_time_utc"].min()
            if (
                isinstance(max_train_ts, datetime)
                and isinstance(min_val_ts, datetime)
                and max_train_ts >= min_val_ts
            ):
                raise ValueError(
                    f"Temporal leakage detected: train max timestamp ({max_train_ts}) "
                    f">= calibration validation min timestamp ({min_val_ts})."
                )
        gbdt_train_df = train_df
        cal_val_df = val_df

    return gbdt_train_df, cal_val_df


@dataclass(frozen=True)
class FoldWindows:
    """Chronologically ordered GBDT / calibration / validation windows of one backtest fold."""

    gbdt_sub_train: pl.DataFrame
    cal_sub_val: pl.DataFrame
    fold_val: pl.DataFrame
    audit: FoldBoundaryAudit


def split_fold_windows(
    split: WalkForwardSplit, *, calibration_start_fraction: float
) -> FoldWindows | None:
    """Cut a walk-forward fold's training window into GBDT and calibration sub-windows.

    The calibration window starts at the unique training timestamp at index
    `max(1, int(n_unique * calibration_start_fraction))`. Returns `None` when the fold has fewer
    than 2 unique training timestamps. The returned audit records every boundary, which satisfies
    `gbdt_train_max < calibrator_min <= calibrator_max < val_min`.
    """
    fold_train = sort_events_chronologically(split.train_df)
    fold_val = sort_events_chronologically(split.val_df)

    unique_train_ts = fold_train["start_time_utc"].unique().sort().to_list()
    if len(unique_train_ts) < 2:
        return None

    cal_split_idx = max(1, int(len(unique_train_ts) * calibration_start_fraction))
    cal_cutoff_ts = unique_train_ts[cal_split_idx]
    gbdt_sub_train = fold_train.filter(pl.col("start_time_utc") < cal_cutoff_ts)
    cal_sub_val = fold_train.filter(pl.col("start_time_utc") >= cal_cutoff_ts)

    gbdt_max_ts = gbdt_sub_train["start_time_utc"].max()
    cal_min_ts = cal_sub_val["start_time_utc"].min()
    cal_max_ts = cal_sub_val["start_time_utc"].max()
    val_min_ts = fold_val["start_time_utc"].min()
    val_max_ts = fold_val["start_time_utc"].max()

    assert isinstance(gbdt_max_ts, datetime)
    assert isinstance(cal_min_ts, datetime)
    assert isinstance(cal_max_ts, datetime)
    assert isinstance(val_min_ts, datetime)
    assert isinstance(val_max_ts, datetime)

    audit = FoldBoundaryAudit(
        fold_index=split.fold_index,
        gbdt_train_max_time=gbdt_max_ts,
        calibrator_min_time=cal_min_ts,
        calibrator_max_time=cal_max_ts,
        val_min_time=val_min_ts,
        val_max_time=val_max_ts,
    )
    return FoldWindows(gbdt_sub_train, cal_sub_val, fold_val, audit)
