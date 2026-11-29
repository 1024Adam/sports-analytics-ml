"""LightGBM fitting helpers for the baseball Stage 1 model (`models/stage1/fit.py`)."""

from __future__ import annotations

import numpy as np
import polars as pl
from lightgbm import LGBMClassifier, LGBMRegressor
from numpy.typing import NDArray

from sports_ml.core.modeling.validation import split_fit_and_calibration


def split_gbdt_and_calibration(
    train_df: pl.DataFrame,
    val_df: pl.DataFrame | None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Chronological `(gbdt_train, calibration_validation)` split with a temporal-leakage guard."""
    return split_fit_and_calibration(train_df, val_df)


def fit_team_run_regressors(
    gbdt_train_df: pl.DataFrame,
    x_all: NDArray[np.float64],
    *,
    leaves: int,
    min_child: int,
    n_estimators: int,
    learning_rate: float,
    random_seed: int,
) -> tuple[LGBMRegressor, LGBMRegressor] | None:
    """Auxiliary Negative-Binomial / Tweedie team-run regressors `(home, away)`, if runs exist."""
    if not {"home_runs", "away_runs"}.issubset(gbdt_train_df.columns):
        return None
    y_hr = np.clip(
        np.asarray(
            gbdt_train_df["home_runs"].cast(pl.Float64).fill_null(4.2).to_numpy(),
            dtype=np.float64,
        ),
        0.0,
        None,
    )
    y_ar = np.clip(
        np.asarray(
            gbdt_train_df["away_runs"].cast(pl.Float64).fill_null(4.0).to_numpy(),
            dtype=np.float64,
        ),
        0.0,
        None,
    )
    reg_h = LGBMRegressor(
        objective="tweedie",
        tweedie_variance_power=1.5,
        n_estimators=max(25, n_estimators // 2),
        learning_rate=learning_rate,
        num_leaves=leaves,
        min_child_samples=min_child,
        random_state=random_seed,
        n_jobs=1,
        verbose=-1,
    )
    reg_a = LGBMRegressor(
        objective="tweedie",
        tweedie_variance_power=1.5,
        n_estimators=max(25, n_estimators // 2),
        learning_rate=learning_rate,
        num_leaves=leaves,
        min_child_samples=min_child,
        random_state=random_seed,
        n_jobs=1,
        verbose=-1,
    )
    reg_h.fit(x_all, y_hr)
    reg_a.fit(x_all, y_ar)
    return reg_h, reg_a


def fit_binary_mlb_classifier(
    x_mlb: NDArray[np.float64],
    y_mlb: NDArray[np.int64],
    *,
    leaves: int,
    n_estimators: int,
    learning_rate: float,
    random_seed: int,
) -> LGBMClassifier:
    """Binary MLB home-win LightGBM head (pads a missing class with a flipped first row)."""
    if len(np.unique(y_mlb)) < 2:
        x_mlb = np.vstack([x_mlb, x_mlb[:1]])
        y_mlb = np.concatenate([y_mlb, np.array([1 - y_mlb[0]], dtype=np.int64)])

    clf_mlb = LGBMClassifier(
        objective="binary",
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        num_leaves=leaves,
        min_child_samples=max(3, min(25, x_mlb.shape[0] // 6)),
        colsample_bytree=0.75,
        subsample=0.80,
        subsample_freq=1,
        reg_alpha=0.8,
        reg_lambda=4.0,
        random_state=random_seed,
        n_jobs=1,
        verbose=-1,
    )
    clf_mlb.fit(x_mlb, y_mlb)
    return clf_mlb


def fit_multiclass_npb_classifier(
    x_npb: NDArray[np.float64],
    y_npb: NDArray[np.int64],
    *,
    leaves: int,
    n_estimators: int,
    learning_rate: float,
    random_seed: int,
) -> LGBMClassifier:
    """3-way NPB 1X2 LightGBM head (pads each missing class with the first row)."""
    present_c = set(np.unique(y_npb).tolist())
    if len(present_c) < 3:
        pad_x = [x_npb]
        pad_y = [y_npb]
        for mc in (0, 1, 2):
            if mc not in present_c:
                pad_x.append(x_npb[:1])
                pad_y.append(np.array([mc], dtype=np.int64))
        x_npb = np.vstack(pad_x)
        y_npb = np.concatenate(pad_y)

    clf_npb = LGBMClassifier(
        objective="multiclass",
        num_class=3,
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        num_leaves=leaves,
        min_child_samples=max(3, min(25, x_npb.shape[0] // 6)),
        colsample_bytree=0.75,
        subsample=0.80,
        subsample_freq=1,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=random_seed,
        n_jobs=1,
        verbose=-1,
    )
    clf_npb.fit(x_npb, y_npb)
    return clf_npb
