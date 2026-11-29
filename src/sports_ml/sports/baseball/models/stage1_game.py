"""Stage 1 League-Aware Calibrated Game Outcome & Run Environment (`models/stage1_game.py`).

Implements:
1. Auxiliary Negative-Binomial / Tweedie team-run regressors (`objective="tweedie"`,
   `tweedie_variance_power=1.5`) estimating pre-game expected runs
   `(expected_home_runs, expected_away_runs)`.
2. Bivariate Negative-Binomial 9-inning + extra-inning run distribution model:
   - MLB (`2-Way Binary`): Unlimited extra innings with Manfred runner boost ->
     `P(Home Win) + P(Away Win) == 1.0`, `P(Draw) == 0.0`.
   - NPB (`3-Way 12-Inning 1X2`): Explicit 12-inning cap (3 extra innings: 10, 11, 12) ->
     `P(Home Win) + P(Draw) + P(Away Win) == 1.0`, plus conditional Draw-No-Bet
     `home_dnb_prob = P(Home Win) / (P(Home Win) + P(Away Win))`.
3. Out-of-fold probability calibration (`ProbabilityCalibrator` for MLB,
   `MulticlassProbabilityCalibrator` for NPB) and walk-forward backtesting with
   `FoldBoundaryAudit`.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import polars as pl
from lightgbm import LGBMClassifier, LGBMRegressor
from numpy.typing import NDArray

from sports_ml.config import RANDOM_SEED
from sports_ml.core.calibration import (
    CalibrationMethod,
    MulticlassProbabilityCalibrator,
    ProbabilityCalibrator,
    clip_probabilities,
    normalize_multiclass_probabilities,
)
from sports_ml.core.market import is_forbidden_market_column
from sports_ml.core.ratings import (
    compute_elo_1x2_probabilities,
    compute_elo_win_probability,
)
from sports_ml.core.temporal import sort_events_chronologically
from sports_ml.core.validation import FoldBoundaryAudit, WalkForwardSplit, WalkForwardValidator
from sports_ml.sports.baseball.features.pipeline import (
    BASEBALL_STAGE1_CANDIDATE_FEATURE_COLS,
)
from sports_ml.sports.baseball.models.arrays import float_column
from sports_ml.sports.baseball.models.negative_binomial import (
    compute_negative_binomial_game_probabilities,
)
from sports_ml.sports.baseball.models.stage1_backtest import (
    BaseballStage1BacktestResult,
    evaluate_mlb_oof,
    evaluate_npb_oof,
)
from sports_ml.sports.baseball.models.stage1_fit import (
    fit_binary_mlb_classifier,
    fit_multiclass_npb_classifier,
    fit_team_run_regressors,
    split_gbdt_and_calibration,
)
from sports_ml.sports.baseball.models.stage1_targets import (
    extract_target_1x2,
    extract_target_binary,
)

__all__ = [
    "BaseballStage1BacktestResult",
    "Stage1BaseballGameModel",
    "compute_negative_binomial_game_probabilities",
    "run_baseball_stage1_walk_forward_backtest",
]


class Stage1BaseballGameModel:
    """Mandatory Stage 1 MLB (2-Way) & NPB (3-Way 12-Inning) outcome and run environment model."""

    def __init__(
        self,
        *,
        calibration_method: CalibrationMethod = "sigmoid",
        elo_blend_weight: float = 0.50,
        nb_run_blend_weight: float = 0.30,
        dispersion_r_mlb: float = 4.2,
        dispersion_r_npb: float = 4.6,
        npb_draw_param: float = 0.032,
        n_estimators: int = 60,
        learning_rate: float = 0.035,
        num_leaves: int = 8,
        random_seed: int = RANDOM_SEED,
    ) -> None:
        self.calibration_method: CalibrationMethod = calibration_method
        self.elo_blend_weight = elo_blend_weight
        self.nb_run_blend_weight = nb_run_blend_weight
        self.dispersion_r_mlb = dispersion_r_mlb
        self.dispersion_r_npb = dispersion_r_npb
        self.npb_draw_param = npb_draw_param
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.random_seed = random_seed

        self.feature_columns: list[str] = []
        self.mlb_calibrator = ProbabilityCalibrator(
            method=calibration_method, random_seed=random_seed
        )
        self.npb_calibrator = MulticlassProbabilityCalibrator(
            method=calibration_method, n_classes=3, random_seed=random_seed
        )
        self._mlb_classifier: LGBMClassifier | None = None
        self._npb_classifier: LGBMClassifier | None = None
        self._home_runs_regressor: LGBMRegressor | None = None
        self._away_runs_regressor: LGBMRegressor | None = None
        self._default_mlb_runs: float = 4.45
        self._default_npb_runs: float = 3.55
        self._mlb_cal_fitted: bool = False
        self._npb_cal_fitted: bool = False
        self._is_fitted: bool = False

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    @staticmethod
    def resolve_feature_columns(df: pl.DataFrame) -> list[str]:
        """Select ordered numerical pre-game feature columns (excluding `market_*` / `*odds*`)."""
        candidate_set = set(BASEBALL_STAGE1_CANDIDATE_FEATURE_COLS)
        preferred = [
            c for c in df.columns if c in candidate_set and not is_forbidden_market_column(c)
        ]
        if preferred:
            return preferred

        excluded = {
            "sport",
            "league",
            "sub_league",
            "season",
            "game_id",
            "event_id",
            "event_seq",
            "game_date",
            "start_time_utc",
            "home_team",
            "away_team",
            "venue_id",
            "venue_name",
            "venue_timezone",
            "game_state",
            "home_sp_id",
            "away_sp_id",
            "home_sp_hand",
            "away_sp_hand",
            "home_runs",
            "away_runs",
            "home_score",
            "away_score",
            "outcome_1x2",
            "home_win",
            "is_tie",
            "scheduled_innings",
            "innings_played",
            "elo_home_post",
            "elo_away_post",
        }
        fallback = [
            col
            for col, dtype in df.schema.items()
            if col not in excluded
            and not is_forbidden_market_column(col)
            and (dtype.is_numeric() or dtype == pl.Boolean)
        ]
        if not fallback:
            raise ValueError("No valid numeric pre-game feature columns found in DataFrame.")
        return fallback

    def _extract_matrix(self, df: pl.DataFrame) -> NDArray[np.float64]:
        mat = df.select(
            [pl.col(c).cast(pl.Float64).fill_null(0.0) for c in self.feature_columns]
        ).to_numpy()
        return np.asarray(mat, dtype=np.float64)

    def _extract_composite_elo_diff(self, df: pl.DataFrame) -> NDArray[np.float64]:
        elo_diff = (
            float_column(df, "diff_elo_pre", 24.0)
            if "diff_elo_pre" in df.columns
            else float_column(df, "elo_diff_pre", 24.0)
        )
        sp_edge = float_column(df, "diff_sp_xfip_edge", 0.0)
        lineup_edge = float_column(df, "diff_lineup_platoon_woba", 0.0)
        bp_edge = float_column(df, "diff_bp_xfip_edge", 0.0)
        return elo_diff + 28.0 * sp_edge + 650.0 * lineup_edge + 12.0 * bp_edge

    def _predict_expected_runs(
        self, df: pl.DataFrame
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Predict expected runs `(lam_home, lam_away)` using Tweedie + sabermetric prior."""
        n = df.height
        leagues = (
            [str(x).upper() for x in df["league"].to_list()]
            if "league" in df.columns
            else ["MLB"] * n
        )
        base_runs = np.array(
            [self._default_npb_runs if lg == "NPB" else self._default_mlb_runs for lg in leagues],
            dtype=np.float64,
        )
        venue_rf = float_column(df, "venue_run_factor", 1.0)
        h_sp_xfip = float_column(df, "home_sp_xfip_shrunk", 4.0)
        a_sp_xfip = float_column(df, "away_sp_xfip_shrunk", 4.0)
        h_woba = float_column(df, "home_lineup_platoon_woba", 0.312)
        a_woba = float_column(df, "away_lineup_platoon_woba", 0.312)
        lg_woba_base = np.array([0.298 if lg == "NPB" else 0.315 for lg in leagues])
        lg_xfip_base = np.array([3.35 if lg == "NPB" else 4.15 for lg in leagues])

        prior_h = np.clip(
            (base_runs + 0.12 + 0.62 * (a_sp_xfip - lg_xfip_base) + 14.0 * (h_woba - lg_woba_base))
            * venue_rf,
            1.20,
            9.50,
        )
        prior_a = np.clip(
            (base_runs - 0.08 + 0.62 * (h_sp_xfip - lg_xfip_base) + 14.0 * (a_woba - lg_woba_base))
            * venue_rf,
            1.10,
            9.50,
        )

        if self._home_runs_regressor is not None and self._away_runs_regressor is not None:
            x_mat = self._extract_matrix(df)
            gbdt_h = np.clip(
                np.asarray(self._home_runs_regressor.predict(x_mat), dtype=np.float64),
                1.10,
                10.50,
            )
            gbdt_a = np.clip(
                np.asarray(self._away_runs_regressor.predict(x_mat), dtype=np.float64),
                1.10,
                10.50,
            )
            return (
                np.clip(0.50 * gbdt_h + 0.50 * prior_h, 1.10, 10.50),
                np.clip(0.50 * gbdt_a + 0.50 * prior_a, 1.10, 10.50),
            )
        return prior_h, prior_a

    def _raw_mlb_binary_probs(self, df: pl.DataFrame) -> NDArray[np.float64]:
        comp_diff = self._extract_composite_elo_diff(df)
        elo_p = np.array(
            [compute_elo_win_probability(float(d)) for d in comp_diff], dtype=np.float64
        )
        lam_h, lam_a = self._predict_expected_runs(df)
        nb_p = np.array(
            [
                compute_negative_binomial_game_probabilities(
                    float(lam_h[i]),
                    float(lam_a[i]),
                    league="MLB",
                    dispersion_r=self.dispersion_r_mlb,
                )[0]
                for i in range(df.height)
            ],
            dtype=np.float64,
        )
        if self._mlb_classifier is not None:
            x_mat = self._extract_matrix(df)
            proba_mat = np.asarray(self._mlb_classifier.predict_proba(x_mat), dtype=np.float64)
            gbdt_p = proba_mat[:, 1]
            w_elo = self.elo_blend_weight
            w_nb = self.nb_run_blend_weight
            w_gbdt = max(0.0, 1.0 - w_elo - w_nb)
            raw = w_gbdt * gbdt_p + w_elo * elo_p + w_nb * nb_p
        else:
            raw = 0.60 * elo_p + 0.40 * nb_p
        return clip_probabilities(raw)

    def _raw_npb_1x2_probs(self, df: pl.DataFrame) -> NDArray[np.float64]:
        comp_diff = self._extract_composite_elo_diff(df)
        elo_1x2 = np.zeros((df.height, 3), dtype=np.float64)
        for i in range(df.height):
            ph, pd, pa = compute_elo_1x2_probabilities(
                float(comp_diff[i]), draw_param=self.npb_draw_param
            )
            elo_1x2[i, 0] = ph
            elo_1x2[i, 1] = pd
            elo_1x2[i, 2] = pa

        lam_h, lam_a = self._predict_expected_runs(df)
        nb_1x2 = np.zeros((df.height, 3), dtype=np.float64)
        for i in range(df.height):
            ph, pd, pa = compute_negative_binomial_game_probabilities(
                float(lam_h[i]),
                float(lam_a[i]),
                league="NPB",
                dispersion_r=self.dispersion_r_npb,
            )
            nb_1x2[i, 0] = ph
            nb_1x2[i, 1] = pd
            nb_1x2[i, 2] = pa

        if self._npb_classifier is not None:
            x_mat = self._extract_matrix(df)
            gbdt_1x2 = normalize_multiclass_probabilities(
                np.asarray(self._npb_classifier.predict_proba(x_mat), dtype=np.float64)
            )
            w_elo = self.elo_blend_weight
            w_nb = self.nb_run_blend_weight
            w_gbdt = max(0.0, 1.0 - w_elo - w_nb)
            blended = w_gbdt * gbdt_1x2 + w_elo * elo_1x2 + w_nb * nb_1x2
        else:
            blended = 0.55 * elo_1x2 + 0.45 * nb_1x2
        return normalize_multiclass_probabilities(blended)

    @staticmethod
    def _extract_target_binary(df: pl.DataFrame) -> NDArray[np.int64]:
        return extract_target_binary(df)

    @staticmethod
    def _extract_target_1x2(df: pl.DataFrame) -> NDArray[np.int64]:
        return extract_target_1x2(df)

    def fit(
        self,
        train_df: pl.DataFrame,
        val_df: pl.DataFrame | None = None,
    ) -> Stage1BaseballGameModel:
        """Fit Tweedie run regressors, MLB/NPB LightGBM classifiers, and out-of-fold calibrators."""
        if train_df.is_empty():
            raise ValueError("train_df cannot be empty.")

        gbdt_train_df, cal_val_df = split_gbdt_and_calibration(train_df, val_df)

        self.feature_columns = self.resolve_feature_columns(gbdt_train_df)
        x_all = self._extract_matrix(gbdt_train_df)

        min_child = max(4, min(30, x_all.shape[0] // 8))
        leaves = max(3, min(self.num_leaves, max(3, x_all.shape[0] // 6)))

        # 1. Fit Auxiliary Negative-Binomial / Tweedie Team-Run Regressors
        run_regressors = fit_team_run_regressors(
            gbdt_train_df,
            x_all,
            leaves=leaves,
            min_child=min_child,
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            random_seed=self.random_seed,
        )
        if run_regressors is not None:
            self._home_runs_regressor, self._away_runs_regressor = run_regressors

        self._fit_mlb_head(gbdt_train_df, cal_val_df, leaves)
        self._fit_npb_head(gbdt_train_df, cal_val_df, leaves)

        self._is_fitted = True
        return self

    def _fit_mlb_head(
        self, gbdt_train_df: pl.DataFrame, cal_val_df: pl.DataFrame, leaves: int
    ) -> None:
        """Fit Binary MLB Head + Calibrator."""
        mlb_train = (
            gbdt_train_df.filter(pl.col("league") == "MLB")
            if "league" in gbdt_train_df.columns
            else gbdt_train_df
        )
        if mlb_train.height == 0:
            mlb_train = gbdt_train_df

        x_mlb = self._extract_matrix(mlb_train)
        y_mlb = self._extract_target_binary(mlb_train)
        self._mlb_classifier = fit_binary_mlb_classifier(
            x_mlb,
            y_mlb,
            leaves=leaves,
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            random_seed=self.random_seed,
        )

        mlb_val = (
            cal_val_df.filter(pl.col("league") == "MLB")
            if "league" in cal_val_df.columns
            else cal_val_df
        )
        if mlb_val.height == 0:
            mlb_val = cal_val_df
        raw_mlb_val = self._raw_mlb_binary_probs(mlb_val)
        y_mlb_val = self._extract_target_binary(mlb_val)
        self.mlb_calibrator.fit(raw_mlb_val, y_mlb_val)
        self._mlb_cal_fitted = True

    def _fit_npb_head(
        self, gbdt_train_df: pl.DataFrame, cal_val_df: pl.DataFrame, leaves: int
    ) -> None:
        """Fit 3-Way NPB Head + Multiclass Calibrator."""
        npb_train = (
            gbdt_train_df.filter(pl.col("league") == "NPB")
            if "league" in gbdt_train_df.columns
            else gbdt_train_df
        )
        if npb_train.height == 0:
            npb_train = gbdt_train_df

        x_npb = self._extract_matrix(npb_train)
        y_npb = self._extract_target_1x2(npb_train)
        self._npb_classifier = fit_multiclass_npb_classifier(
            x_npb,
            y_npb,
            leaves=leaves,
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            random_seed=self.random_seed,
        )

        npb_val = (
            cal_val_df.filter(pl.col("league") == "NPB")
            if "league" in cal_val_df.columns
            else cal_val_df
        )
        if npb_val.height == 0:
            npb_val = cal_val_df
        raw_npb_val = self._raw_npb_1x2_probs(npb_val)
        y_npb_val = self._extract_target_1x2(npb_val)
        self.npb_calibrator.fit(raw_npb_val, y_npb_val)
        self._npb_cal_fitted = True

    def predict(self, features_df: pl.DataFrame) -> pl.DataFrame:
        """Predict calibrated outcome probabilities (`2-way MLB` & `3-way NPB`) & expected runs."""
        if not self._is_fitted:
            raise RuntimeError("Stage1BaseballGameModel must be fitted before calling predict.")

        if features_df.is_empty():
            return features_df.with_columns(
                pl.lit(None, dtype=pl.Float64).alias("home_win_prob"),
                pl.lit(None, dtype=pl.Float64).alias("draw_prob"),
                pl.lit(None, dtype=pl.Float64).alias("away_win_prob"),
                pl.lit(None, dtype=pl.Float64).alias("home_dnb_prob"),
                pl.lit(None, dtype=pl.Float64).alias("away_dnb_prob"),
                pl.lit(None, dtype=pl.Float64).alias("expected_home_runs"),
                pl.lit(None, dtype=pl.Float64).alias("expected_away_runs"),
            )

        n = features_df.height
        leagues = (
            [str(x).upper() for x in features_df["league"].to_list()]
            if "league" in features_df.columns
            else ["MLB"] * n
        )

        # Compute MLB calibrated 2-way probabilities and NPB calibrated 3-way probabilities
        raw_mlb = self._raw_mlb_binary_probs(features_df)
        cal_mlb_home = clip_probabilities(self.mlb_calibrator.predict_proba(raw_mlb))

        raw_npb_1x2 = self._raw_npb_1x2_probs(features_df)
        cal_npb_1x2 = normalize_multiclass_probabilities(
            self.npb_calibrator.predict_proba(raw_npb_1x2)
        )

        lam_h, lam_a = self._predict_expected_runs(features_df)

        p_home_out = np.zeros(n, dtype=np.float64)
        p_draw_out = np.zeros(n, dtype=np.float64)
        p_away_out = np.zeros(n, dtype=np.float64)
        p_home_dnb_out = np.zeros(n, dtype=np.float64)
        p_away_dnb_out = np.zeros(n, dtype=np.float64)
        exp_h_out = np.zeros(n, dtype=np.float64)
        exp_a_out = np.zeros(n, dtype=np.float64)

        for i in range(n):
            if leagues[i] == "NPB":
                # Blend calibrated 1X2 with Negative-Binomial 12-inning structural tie sensitivity
                nb_ph, nb_pd, nb_pa = compute_negative_binomial_game_probabilities(
                    float(lam_h[i]),
                    float(lam_a[i]),
                    league="NPB",
                    dispersion_r=self.dispersion_r_npb,
                )
                ph = 0.65 * float(cal_npb_1x2[i, 0]) + 0.35 * nb_ph
                pd = 0.45 * float(cal_npb_1x2[i, 1]) + 0.55 * nb_pd
                pa = 0.65 * float(cal_npb_1x2[i, 2]) + 0.35 * nb_pa
                tot = ph + pd + pa
                ph = float(np.clip(ph / tot, 1e-6, 1.0 - 2e-6))
                pd = float(np.clip(pd / tot, 1e-6, 1.0 - ph - 1e-6))
                pa = 1.0 - ph - pd

                p_home_out[i] = ph
                p_draw_out[i] = pd
                p_away_out[i] = pa
                decisive = max(ph + pa, 1e-9)
                p_home_dnb_out[i] = ph / decisive
                p_away_dnb_out[i] = 1.0 - p_home_dnb_out[i]
            else:
                nb_ph, _, _ = compute_negative_binomial_game_probabilities(
                    float(lam_h[i]),
                    float(lam_a[i]),
                    league="MLB",
                    dispersion_r=self.dispersion_r_mlb,
                )
                ph = float(np.clip(0.75 * float(cal_mlb_home[i]) + 0.25 * nb_ph, 1e-6, 1.0 - 1e-6))
                pa = 1.0 - ph
                p_home_out[i] = ph
                p_draw_out[i] = 0.0
                p_away_out[i] = pa
                p_home_dnb_out[i] = ph
                p_away_dnb_out[i] = pa

            # Reconcile expected runs with win probability direction
            tot_runs = float(np.clip(lam_h[i] + lam_a[i], 3.0, 16.0))
            share_h = float(
                np.clip(0.50 + 0.35 * (p_home_dnb_out[i] - p_away_dnb_out[i]), 0.25, 0.75)
            )
            exp_h_out[i] = float(np.clip(0.60 * lam_h[i] + 0.40 * (tot_runs * share_h), 1.10, 10.5))
            exp_a_out[i] = float(
                np.clip(0.60 * lam_a[i] + 0.40 * (tot_runs * (1.0 - share_h)), 1.10, 10.5)
            )

        return features_df.with_columns(
            pl.Series("home_win_prob", p_home_out, dtype=pl.Float64),
            pl.Series("draw_prob", p_draw_out, dtype=pl.Float64),
            pl.Series("away_win_prob", p_away_out, dtype=pl.Float64),
            pl.Series("home_dnb_prob", p_home_dnb_out, dtype=pl.Float64),
            pl.Series("away_dnb_prob", p_away_dnb_out, dtype=pl.Float64),
            pl.Series("expected_home_runs", exp_h_out, dtype=pl.Float64),
            pl.Series("expected_away_runs", exp_a_out, dtype=pl.Float64),
            pl.Series("stage1_home_win_prob", p_home_out, dtype=pl.Float64),
            pl.Series("stage1_away_win_prob", p_away_out, dtype=pl.Float64),
            pl.Series("stage1_expected_home_runs", exp_h_out, dtype=pl.Float64),
            pl.Series("stage1_expected_away_runs", exp_a_out, dtype=pl.Float64),
        )


def _run_backtest_fold(
    split: WalkForwardSplit,
    *,
    calibration_method: CalibrationMethod,
    random_seed: int,
) -> tuple[pl.DataFrame, FoldBoundaryAudit] | None:
    """Fit on one fold's sub-train/calibration windows and predict its validation window."""
    fold_train = sort_events_chronologically(split.train_df)
    fold_val = sort_events_chronologically(split.val_df)

    unique_train_ts = fold_train["start_time_utc"].unique().sort().to_list()
    if len(unique_train_ts) < 2:
        return None

    cal_split_idx = max(1, int(len(unique_train_ts) * 0.8))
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

    model = Stage1BaseballGameModel(
        calibration_method=calibration_method,
        random_seed=random_seed,
    )
    model.fit(gbdt_sub_train, cal_sub_val)
    preds = model.predict(fold_val).with_columns(
        pl.lit(split.fold_index, dtype=pl.Int32).alias("fold_index")
    )
    return preds, audit


def run_baseball_stage1_walk_forward_backtest(
    features_df: pl.DataFrame,
    *,
    n_splits: int = 3,
    min_train_groups: int = 8,
    calibration_method: CalibrationMethod = "sigmoid",
    random_seed: int = RANDOM_SEED,
) -> BaseballStage1BacktestResult:
    """Execute leak-free walk-forward backtest for MLB (2-Way) & NPB (3-Way + DNB)."""
    completed = features_df.filter(
        pl.col("outcome_1x2").is_not_null()
        if "outcome_1x2" in features_df.columns
        else pl.col("home_runs").is_not_null()
    )
    sorted_df = sort_events_chronologically(completed)

    validator = WalkForwardValidator(
        n_splits=n_splits,
        min_train_groups=min_train_groups,
        expanding=True,
    )
    splits = validator.split(sorted_df)

    oof_frames: list[pl.DataFrame] = []
    fold_audits: list[FoldBoundaryAudit] = []

    for split in splits:
        fold = _run_backtest_fold(
            split, calibration_method=calibration_method, random_seed=random_seed
        )
        if fold is None:
            continue
        preds, audit = fold
        fold_audits.append(audit)
        oof_frames.append(preds)

    if not oof_frames:
        raise ValueError("No valid walk-forward splits produced out-of-fold predictions.")

    oof_df = pl.concat(oof_frames, how="vertical")

    mlb_report = evaluate_mlb_oof(oof_df)
    npb_report, npb_dnb_ll = evaluate_npb_oof(oof_df)

    return BaseballStage1BacktestResult(
        oof_predictions=oof_df,
        mlb_benchmark_report=mlb_report,
        npb_benchmark_report=npb_report,
        npb_dnb_log_loss=npb_dnb_ll,
        fold_audits=fold_audits,
    )
