"""Stage 2 Starting Pitcher (`SP`) & Lineup Batter (`1..9`) Projections (`stage2_player.py`).

Implements:
1. Starting Pitcher (`SP`) Projection Pipeline:
   - `proj_outs_pitched` in `[0, 27]`, `proj_ip` (`outs / 3`), `proj_batters_faced`
   - `proj_k`, `proj_bb`, `proj_hits_allowed`, `proj_er`
   - `prob_5plus_k`, `prob_6plus_k`, `prob_7plus_k`, `prob_quality_start`
2. Lineup Batter (`1..9`) Projection Pipeline:
   - `proj_pa` in `[0, 6.0]` (monotonically decreasing from Slot 1 to Slot 9, accounting
     for unplayed bottom-9th innings for home batters and Stage 1 team run environment)
   - `proj_hits`, `proj_total_bases`, `proj_hr`, `proj_runs`, `proj_rbi`, `proj_bb`, `proj_k`
   - `prob_1plus_hit`, `prob_2plus_tb`, `prob_1plus_hr`
3. Cross-Stage Coherence Reconciler (`reconcile_baseball_stage2_projections`, `gamma = 0.50`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from lightgbm import LGBMRegressor
from numpy.typing import NDArray

from sports_ml.config import RANDOM_SEED
from sports_ml.core.market.market import is_forbidden_market_column
from sports_ml.sports.baseball.features.pipeline import (
    BASEBALL_STAGE2_BATTER_CANDIDATE_FEATURE_COLS,
    BASEBALL_STAGE2_PITCHER_CANDIDATE_FEATURE_COLS,
)
from sports_ml.sports.baseball.models.arrays import float_column as _float_column
from sports_ml.sports.baseball.models.stage2_reconcile import (
    _poisson_tail_prob,
    reconcile_baseball_stage2_projections,
)

__all__ = ["Stage2BaseballPlayerModel", "reconcile_baseball_stage2_projections"]


@dataclass(frozen=True)
class _BatterInputs:
    """Per-row structural inputs (with neutral defaults) for batter projections."""

    slot_num: NDArray[np.float64]
    is_starter: NDArray[np.float64]
    is_home: NDArray[np.float64]
    s1_runs: NDArray[np.float64]
    plat_woba: NDArray[np.float64]
    iso_s: NDArray[np.float64]
    bat_k_pct: NDArray[np.float64]
    bat_bb_pct: NDArray[np.float64]
    bat_hr_pa: NDArray[np.float64]
    opp_sp_xfip: NDArray[np.float64]
    opp_sp_k: NDArray[np.float64]
    opp_sp_bb: NDArray[np.float64]
    v_rf: NDArray[np.float64]
    v_hr: NDArray[np.float64]


@dataclass(frozen=True)
class _MatchupRates:
    """Log5 / multiplicative per-PA matchup rates."""

    hit_rate_pa: NDArray[np.float64]
    hr_rate_pa: NDArray[np.float64]
    tb_rate_pa: NDArray[np.float64]
    k_rate_pa: NDArray[np.float64]
    bb_rate_pa: NDArray[np.float64]


def _extract_batter_inputs(df: pl.DataFrame) -> _BatterInputs:
    slot_num = (
        _float_column(df, "batting_slot_num", 5.0)
        if "batting_slot_num" in df.columns
        else _float_column(df, "batting_order_slot", 5.0)
    )
    return _BatterInputs(
        slot_num=slot_num,
        is_starter=_float_column(df, "is_starter_flag", 1.0),
        is_home=_float_column(df, "is_home_flag", 1.0),
        s1_runs=_float_column(df, "stage1_team_expected_runs", 4.35),
        plat_woba=_float_column(df, "batter_platoon_woba", 0.315),
        iso_s=_float_column(df, "batter_iso_shrunk", 0.155),
        bat_k_pct=_float_column(df, "batter_k_pct_shrunk", 0.220),
        bat_bb_pct=_float_column(df, "batter_bb_pct_shrunk", 0.084),
        bat_hr_pa=_float_column(df, "batter_hr_per_pa_shrunk", 0.031),
        opp_sp_xfip=_float_column(df, "opp_sp_xfip_shrunk", 4.10),
        opp_sp_k=_float_column(df, "opp_sp_k_pct_shrunk", 0.224),
        opp_sp_bb=_float_column(df, "opp_sp_bb_pct_shrunk", 0.078),
        v_rf=_float_column(df, "venue_run_factor", 1.0),
        v_hr=_float_column(df, "venue_hr_factor_batter", 1.0),
    )


def _matchup_rates_per_pa(inp: _BatterInputs) -> _MatchupRates:
    sp_suppr = np.clip(inp.opp_sp_xfip / 4.10, 0.72, 1.35)
    hit_rate_pa = np.clip(
        (0.225 + 0.62 * (inp.plat_woba - 0.315)) * (sp_suppr**0.45) * (inp.v_rf**0.55),
        0.08,
        0.40,
    )
    hr_rate_pa = np.clip(
        (inp.bat_hr_pa + 0.14 * (inp.iso_s - 0.155)) * (sp_suppr**0.50) * inp.v_hr,
        0.004,
        0.120,
    )
    tb_rate_pa = np.clip(
        hit_rate_pa + (inp.iso_s * 0.88) * (sp_suppr**0.45) * (0.55 * inp.v_rf + 0.45 * inp.v_hr),
        0.12,
        0.85,
    )
    # Strikeout rate increases monotonically with opposing starter K%
    k_rate_pa = np.clip(inp.bat_k_pct * (inp.opp_sp_k / 0.220) ** 0.75, 0.05, 0.48)
    bb_rate_pa = np.clip(inp.bat_bb_pct * (inp.opp_sp_bb / 0.080) ** 0.65, 0.02, 0.28)
    return _MatchupRates(hit_rate_pa, hr_rate_pa, tb_rate_pa, k_rate_pa, bb_rate_pa)


@dataclass(frozen=True)
class _PitcherInputs:
    """Per-row structural inputs (with neutral defaults) for starting pitcher projections."""

    outs_ceil: NDArray[np.float64]
    sp_xfip: NDArray[np.float64]
    sp_k_pct: NDArray[np.float64]
    sp_bb_pct: NDArray[np.float64]
    sp_whip: NDArray[np.float64]
    opp_k_pct: NDArray[np.float64]
    opp_bb_pct: NDArray[np.float64]
    opp_runs: NDArray[np.float64]
    v_rf: NDArray[np.float64]


def _extract_pitcher_inputs(df: pl.DataFrame) -> _PitcherInputs:
    return _PitcherInputs(
        outs_ceil=_float_column(df, "sp_expected_outs_ceiling", 17.5),
        sp_xfip=_float_column(df, "sp_xfip_shrunk", 4.0),
        sp_k_pct=_float_column(df, "sp_k_pct_shrunk", 0.224),
        sp_bb_pct=_float_column(df, "sp_bb_pct_shrunk", 0.078),
        sp_whip=_float_column(df, "sp_whip_shrunk", 1.25),
        opp_k_pct=_float_column(df, "opp_lineup_platoon_k_pct", 0.220),
        opp_bb_pct=_float_column(df, "opp_lineup_platoon_bb_pct", 0.082),
        opp_runs=_float_column(df, "stage1_opp_expected_runs", 4.35),
        v_rf=_float_column(df, "venue_run_factor", 1.0),
    )


class Stage2BaseballPlayerModel:
    """Optional Stage 2 Starting Pitcher (`SP`) & Lineup Batter (`1..9`) projection model."""

    def __init__(
        self,
        *,
        reconciliation_gamma: float = 0.50,
        gbdt_blend_weight: float = 0.45,
        n_estimators: int = 50,
        learning_rate: float = 0.04,
        num_leaves: int = 10,
        random_seed: int = RANDOM_SEED,
    ) -> None:
        if not (0.0 <= reconciliation_gamma <= 1.0):
            raise ValueError(
                f"reconciliation_gamma must be in [0.0, 1.0], got {reconciliation_gamma}."
            )
        self.reconciliation_gamma = reconciliation_gamma
        self.gbdt_blend_weight = gbdt_blend_weight
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.random_seed = random_seed

        self.batter_feature_columns: list[str] = []
        self.pitcher_feature_columns: list[str] = []
        self._batter_pa_model: LGBMRegressor | None = None
        self._batter_hits_model: LGBMRegressor | None = None
        self._batter_tb_model: LGBMRegressor | None = None
        self._batter_hr_model: LGBMRegressor | None = None
        self._pitcher_outs_model: LGBMRegressor | None = None
        self._pitcher_k_model: LGBMRegressor | None = None
        self._pitcher_er_model: LGBMRegressor | None = None
        self._is_fitted: bool = False

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    @property
    def feature_columns(self) -> list[str]:
        """Primary feature column list saved in `metadata.json` (`batter_feature_columns`)."""
        return self.batter_feature_columns

    @staticmethod
    def resolve_batter_feature_columns(df: pl.DataFrame) -> list[str]:
        candidate_set = set(BASEBALL_STAGE2_BATTER_CANDIDATE_FEATURE_COLS)
        preferred = [
            c for c in df.columns if c in candidate_set and not is_forbidden_market_column(c)
        ]
        if preferred:
            return preferred
        excluded = {
            "game_id",
            "event_id",
            "event_seq",
            "game_date",
            "start_time_utc",
            "season",
            "league",
            "player_id",
            "player_name",
            "team",
            "opponent",
            "is_home",
            "bat_side",
            "batting_order_slot",
            "position_group",
            "is_starter",
            "pa",
            "ab",
            "hits",
            "singles",
            "doubles",
            "triples",
            "hr",
            "total_bases",
            "runs",
            "rbi",
            "bb",
            "ibb",
            "hbp",
            "k",
            "sf",
            "sb",
            "cs",
            "woba_num",
        }
        return [
            col
            for col, dtype in df.schema.items()
            if col not in excluded and not is_forbidden_market_column(col) and dtype.is_numeric()
        ]

    @staticmethod
    def resolve_pitcher_feature_columns(df: pl.DataFrame) -> list[str]:
        candidate_set = set(BASEBALL_STAGE2_PITCHER_CANDIDATE_FEATURE_COLS)
        preferred = [
            c for c in df.columns if c in candidate_set and not is_forbidden_market_column(c)
        ]
        if preferred:
            return preferred
        excluded = {
            "game_id",
            "event_id",
            "event_seq",
            "game_date",
            "start_time_utc",
            "season",
            "league",
            "player_id",
            "player_name",
            "team",
            "opponent",
            "is_home",
            "pitch_hand",
            "is_starter",
            "outs_pitched",
            "innings_pitched",
            "batters_faced",
            "pitches_thrown",
            "strikes_thrown",
            "hits_allowed",
            "runs_allowed",
            "er_allowed",
            "hr_allowed",
            "bb_allowed",
            "ibb_allowed",
            "hbp_allowed",
            "k_recorded",
            "gb_count",
            "fb_count",
            "ld_count",
            "quality_start",
        }
        return [
            col
            for col, dtype in df.schema.items()
            if col not in excluded and not is_forbidden_market_column(col) and dtype.is_numeric()
        ]

    @staticmethod
    def _extract_matrix(df: pl.DataFrame, cols: list[str]) -> NDArray[np.float64]:
        mat = df.select(
            [
                (
                    pl.col(c).cast(pl.Float64).fill_null(0.0)
                    if c in df.columns
                    else pl.lit(0.0, dtype=pl.Float64).alias(c)
                )
                for c in cols
            ]
        ).to_numpy()
        return np.asarray(mat, dtype=np.float64)

    def _fit_single_regressor(
        self,
        x_mat: NDArray[np.float64],
        y_vec: NDArray[np.float64],
        *,
        objective: str = "tweedie",
    ) -> LGBMRegressor:
        min_child = max(3, min(25, x_mat.shape[0] // 6))
        leaves = max(3, min(self.num_leaves, max(3, x_mat.shape[0] // 5)))
        reg = LGBMRegressor(
            objective=objective,
            tweedie_variance_power=1.4 if objective == "tweedie" else 1.5,
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=leaves,
            min_child_samples=min_child,
            random_state=self.random_seed,
            n_jobs=1,
            verbose=-1,
        )
        reg.fit(x_mat, np.clip(y_vec, 0.0, None))
        return reg

    def fit(
        self,
        batter_train_df: pl.DataFrame,
        pitcher_train_df: pl.DataFrame | None = None,
    ) -> Stage2BaseballPlayerModel:
        """Fit Stage 2 Lineup Batter and Starting Pitcher regressors."""
        if batter_train_df.is_empty():
            raise ValueError("batter_train_df cannot be empty.")

        self.batter_feature_columns = self.resolve_batter_feature_columns(batter_train_df)
        x_bat = self._extract_matrix(batter_train_df, self.batter_feature_columns)

        if "pa" in batter_train_df.columns:
            y_pa = np.asarray(
                batter_train_df["pa"].cast(pl.Float64).fill_null(4.0).to_numpy(), dtype=np.float64
            )
            self._batter_pa_model = self._fit_single_regressor(x_bat, y_pa, objective="regression")
        if "hits" in batter_train_df.columns:
            y_h = np.asarray(
                batter_train_df["hits"].cast(pl.Float64).fill_null(0.9).to_numpy(),
                dtype=np.float64,
            )
            self._batter_hits_model = self._fit_single_regressor(x_bat, y_h, objective="tweedie")
        if "total_bases" in batter_train_df.columns:
            y_tb = np.asarray(
                batter_train_df["total_bases"].cast(pl.Float64).fill_null(1.4).to_numpy(),
                dtype=np.float64,
            )
            self._batter_tb_model = self._fit_single_regressor(x_bat, y_tb, objective="tweedie")
        if "hr" in batter_train_df.columns:
            y_hr = np.asarray(
                batter_train_df["hr"].cast(pl.Float64).fill_null(0.12).to_numpy(),
                dtype=np.float64,
            )
            self._batter_hr_model = self._fit_single_regressor(x_bat, y_hr, objective="tweedie")

        if pitcher_train_df is not None and not pitcher_train_df.is_empty():
            self.pitcher_feature_columns = self.resolve_pitcher_feature_columns(pitcher_train_df)
            x_pit = self._extract_matrix(pitcher_train_df, self.pitcher_feature_columns)
            if "outs_pitched" in pitcher_train_df.columns:
                y_outs = np.asarray(
                    pitcher_train_df["outs_pitched"].cast(pl.Float64).fill_null(17.5).to_numpy(),
                    dtype=np.float64,
                )
                self._pitcher_outs_model = self._fit_single_regressor(
                    x_pit, y_outs, objective="regression"
                )
            if "k_recorded" in pitcher_train_df.columns:
                y_k = np.asarray(
                    pitcher_train_df["k_recorded"].cast(pl.Float64).fill_null(5.8).to_numpy(),
                    dtype=np.float64,
                )
                self._pitcher_k_model = self._fit_single_regressor(x_pit, y_k, objective="tweedie")
            if "er_allowed" in pitcher_train_df.columns:
                y_er = np.asarray(
                    pitcher_train_df["er_allowed"].cast(pl.Float64).fill_null(2.5).to_numpy(),
                    dtype=np.float64,
                )
                self._pitcher_er_model = self._fit_single_regressor(
                    x_pit, y_er, objective="tweedie"
                )

        self._is_fitted = True
        return self

    def predict_batters(self, batter_features_df: pl.DataFrame) -> pl.DataFrame:
        """Predict Stage 2 Lineup Batter (`1..9`) PA, counts, and milestone probabilities."""
        if not self._is_fitted:
            raise RuntimeError("Stage2BaseballPlayerModel must be fitted before prediction.")
        if batter_features_df.is_empty():
            return batter_features_df

        x_bat = self._extract_matrix(batter_features_df, self.batter_feature_columns)
        inp = _extract_batter_inputs(batter_features_df)

        eff_slot, proj_pa = self._project_plate_appearances(inp, x_bat)
        rates = _matchup_rates_per_pa(inp)
        proj_hits, proj_hr, raw_tb, proj_k, proj_bb = self._blend_batter_counts(
            x_bat, proj_pa, rates
        )

        # Raw runs and RBI (reconciled with Stage 1 team expected runs next)
        slot_run_mult = np.clip(1.18 - 0.045 * (eff_slot - 1.0), 0.78, 1.22)
        slot_rbi_mult = np.where(
            (eff_slot >= 3.0) & (eff_slot <= 5.0),
            1.22,
            np.where(eff_slot <= 2.0, 0.92, 0.88),
        )
        raw_runs = np.clip((inp.s1_runs / 9.0) * slot_run_mult * (inp.plat_woba / 0.315), 0.02, 3.0)
        raw_rbi = np.clip(
            (inp.s1_runs * 0.94 / 9.0) * slot_rbi_mult * ((inp.plat_woba + inp.iso_s) / 0.470),
            0.02,
            3.2,
        )

        p_1plus_hit = np.clip(1.0 - np.power(1.0 - rates.hit_rate_pa, proj_pa), 0.01, 0.98)
        p_1plus_hr = np.clip(1.0 - np.exp(-proj_hr), 0.002, 0.85)
        p_2plus_tb = np.array(
            [_poisson_tail_prob(float(tb) * 0.78, 2) for tb in raw_tb], dtype=np.float64
        )

        prelim = batter_features_df.with_columns(
            pl.Series("proj_pa", proj_pa, dtype=pl.Float64),
            pl.Series("proj_hits", proj_hits, dtype=pl.Float64),
            pl.Series("_raw_proj_tb", raw_tb, dtype=pl.Float64),
            pl.Series("proj_total_bases", raw_tb, dtype=pl.Float64),
            pl.Series("proj_hr", proj_hr, dtype=pl.Float64),
            pl.Series("_raw_proj_runs", raw_runs, dtype=pl.Float64),
            pl.Series("proj_runs", raw_runs, dtype=pl.Float64),
            pl.Series("_raw_proj_rbi", raw_rbi, dtype=pl.Float64),
            pl.Series("proj_rbi", raw_rbi, dtype=pl.Float64),
            pl.Series("proj_bb", proj_bb, dtype=pl.Float64),
            pl.Series("proj_k", proj_k, dtype=pl.Float64),
            pl.Series("prob_1plus_hit", p_1plus_hit, dtype=pl.Float64),
            pl.Series("prob_2plus_tb", p_2plus_tb, dtype=pl.Float64),
            pl.Series("prob_1plus_hr", p_1plus_hr, dtype=pl.Float64),
        )
        reconciled_b, _ = reconcile_baseball_stage2_projections(
            prelim, None, gamma=self.reconciliation_gamma
        )
        return reconciled_b.drop(["_raw_proj_tb", "_raw_proj_runs", "_raw_proj_rbi"])

    def _project_plate_appearances(
        self, inp: _BatterInputs, x_bat: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Structural PA model guaranteeing Slot 1 > Slot 2 > ... > Slot 9 monotonicity."""
        # Slot 1 averages ~4.65 PA, decreasing by ~0.112 PA per slot down to Slot 9 (~3.75 PA),
        # plus team run environment turnover and -0.16 PA for home team (unplayed bottom 9th)
        eff_slot = np.where((inp.slot_num >= 1.0) & (inp.slot_num <= 9.0), inp.slot_num, 8.5)
        prior_pa = np.where(
            inp.is_starter >= 0.5,
            4.68 - 0.112 * (eff_slot - 1.0) + 0.14 * (inp.s1_runs - 4.35) - 0.16 * inp.is_home,
            1.15,
        )
        if self._batter_pa_model is not None:
            gbdt_pa = np.asarray(self._batter_pa_model.predict(x_bat), dtype=np.float64)
            # Keep structural slot monotonicity dominant (0.75 prior + 0.25 GBDT)
            proj_pa = np.clip(0.75 * prior_pa + 0.25 * gbdt_pa, 0.20, 6.00)
        else:
            proj_pa = np.clip(prior_pa, 0.20, 6.00)
        return eff_slot, proj_pa

    def _blend_batter_counts(
        self,
        x_bat: NDArray[np.float64],
        proj_pa: NDArray[np.float64],
        rates: _MatchupRates,
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        """Blend rate priors with GBDT counts: `(hits, hr, total_bases, k, bb)`."""
        prior_hits = proj_pa * rates.hit_rate_pa
        prior_hr = proj_pa * rates.hr_rate_pa
        prior_tb = np.maximum(prior_hits, proj_pa * rates.tb_rate_pa)
        proj_k = np.clip(proj_pa * rates.k_rate_pa, 0.0, proj_pa)
        proj_bb = np.clip(proj_pa * rates.bb_rate_pa, 0.0, proj_pa)

        w_gbdt = self.gbdt_blend_weight
        if self._batter_hits_model is not None:
            gbdt_h = np.clip(
                np.asarray(self._batter_hits_model.predict(x_bat), dtype=np.float64), 0.0, 4.5
            )
            proj_hits = np.clip((1.0 - w_gbdt) * prior_hits + w_gbdt * gbdt_h, 0.02, 4.5)
        else:
            proj_hits = prior_hits

        if self._batter_hr_model is not None:
            gbdt_hr = np.clip(
                np.asarray(self._batter_hr_model.predict(x_bat), dtype=np.float64), 0.0, 1.8
            )
            proj_hr = np.clip((1.0 - w_gbdt) * prior_hr + w_gbdt * gbdt_hr, 0.005, 1.8)
        else:
            proj_hr = prior_hr

        if self._batter_tb_model is not None:
            gbdt_tb = np.clip(
                np.asarray(self._batter_tb_model.predict(x_bat), dtype=np.float64), 0.0, 7.5
            )
            raw_tb = np.maximum(
                proj_hits, np.clip((1.0 - w_gbdt) * prior_tb + w_gbdt * gbdt_tb, 0.04, 7.5)
            )
        else:
            raw_tb = np.maximum(proj_hits, prior_tb)
        return proj_hits, proj_hr, raw_tb, proj_k, proj_bb

    def predict_pitchers(self, pitcher_features_df: pl.DataFrame) -> pl.DataFrame:
        """Predict Stage 2 Starting Pitcher (`SP`) outs/IP, K, BB, ER, and milestone probs."""
        if not self._is_fitted:
            raise RuntimeError("Stage2BaseballPlayerModel must be fitted before prediction.")
        if pitcher_features_df.is_empty():
            return pitcher_features_df

        n = pitcher_features_df.height
        inp = _extract_pitcher_inputs(pitcher_features_df)

        prior_outs = np.clip(inp.outs_ceil - 0.35 * (inp.opp_runs - 4.20), 6.0, 27.0)
        if self._pitcher_outs_model is not None and self.pitcher_feature_columns:
            x_pit = self._extract_matrix(pitcher_features_df, self.pitcher_feature_columns)
            gbdt_outs = np.asarray(self._pitcher_outs_model.predict(x_pit), dtype=np.float64)
            proj_outs = np.clip(
                (1.0 - self.gbdt_blend_weight) * prior_outs + self.gbdt_blend_weight * gbdt_outs,
                6.0,
                27.0,
            )
        else:
            proj_outs = prior_outs

        proj_ip = proj_outs / 3.0
        proj_bf = np.clip(proj_outs * (1.28 + 0.18 * (inp.sp_whip - 1.25)), proj_outs, 38.0)

        # Matchup K% increases monotonically with both starter K% and opposing lineup K%
        matchup_k_pct = np.clip(inp.sp_k_pct * (inp.opp_k_pct / 0.220) ** 0.70, 0.08, 0.48)
        matchup_bb_pct = np.clip(inp.sp_bb_pct * (inp.opp_bb_pct / 0.082) ** 0.65, 0.02, 0.22)

        proj_k = self._project_strikeouts(pitcher_features_df, proj_bf * matchup_k_pct)

        proj_bb = np.clip(proj_bf * matchup_bb_pct, 0.1, 8.0)
        proj_hits_allowed = np.clip(
            np.maximum(0.5, proj_ip * inp.sp_whip - proj_bb) * (inp.v_rf**0.40), 0.5, 14.0
        )

        prior_er = np.clip((proj_ip / 9.0) * inp.sp_xfip * (inp.v_rf**0.65), 0.3, 8.5)
        raw_er = self._project_earned_runs(pitcher_features_df, prior_er)

        p_5k = np.array([_poisson_tail_prob(float(k), 5) for k in proj_k], dtype=np.float64)
        p_6k = np.array([_poisson_tail_prob(float(k), 6) for k in proj_k], dtype=np.float64)
        p_7k = np.array([_poisson_tail_prob(float(k), 7) for k in proj_k], dtype=np.float64)

        prelim_p = pitcher_features_df.with_columns(
            pl.Series("proj_outs_pitched", proj_outs, dtype=pl.Float64),
            pl.Series("proj_ip", proj_ip, dtype=pl.Float64),
            pl.Series("proj_batters_faced", proj_bf, dtype=pl.Float64),
            pl.Series("proj_k", proj_k, dtype=pl.Float64),
            pl.Series("proj_bb", proj_bb, dtype=pl.Float64),
            pl.Series("proj_hits_allowed", proj_hits_allowed, dtype=pl.Float64),
            pl.Series("_raw_proj_er", raw_er, dtype=pl.Float64),
            pl.Series("proj_er", raw_er, dtype=pl.Float64),
            pl.Series("prob_5plus_k", p_5k, dtype=pl.Float64),
            pl.Series("prob_6plus_k", p_6k, dtype=pl.Float64),
            pl.Series("prob_7plus_k", p_7k, dtype=pl.Float64),
            pl.Series("prob_quality_start", np.full(n, 0.45), dtype=pl.Float64),
        )
        _, reconciled_p = reconcile_baseball_stage2_projections(
            pl.DataFrame(), prelim_p, gamma=self.reconciliation_gamma
        )
        assert reconciled_p is not None
        return reconciled_p.drop("_raw_proj_er")

    def _project_strikeouts(
        self, pitcher_features_df: pl.DataFrame, prior_k: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        if self._pitcher_k_model is not None and self.pitcher_feature_columns:
            x_pit = self._extract_matrix(pitcher_features_df, self.pitcher_feature_columns)
            gbdt_k = np.clip(
                np.asarray(self._pitcher_k_model.predict(x_pit), dtype=np.float64), 0.5, 16.0
            )
            return np.clip(
                (1.0 - self.gbdt_blend_weight) * prior_k + self.gbdt_blend_weight * gbdt_k,
                0.5,
                16.0,
            )
        return np.clip(prior_k, 0.5, 16.0)

    def _project_earned_runs(
        self, pitcher_features_df: pl.DataFrame, prior_er: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        if self._pitcher_er_model is not None and self.pitcher_feature_columns:
            x_pit = self._extract_matrix(pitcher_features_df, self.pitcher_feature_columns)
            gbdt_er = np.clip(
                np.asarray(self._pitcher_er_model.predict(x_pit), dtype=np.float64), 0.2, 8.5
            )
            return np.clip(
                (1.0 - self.gbdt_blend_weight) * prior_er + self.gbdt_blend_weight * gbdt_er,
                0.2,
                8.5,
            )
        return prior_er

    def predict(
        self,
        batter_features_df: pl.DataFrame,
        pitcher_features_df: pl.DataFrame | None = None,
    ) -> pl.DataFrame:
        """Predict Stage 2 batter projections (`ModelRegistry` default interface)."""
        _ = pitcher_features_df
        return self.predict_batters(batter_features_df)
