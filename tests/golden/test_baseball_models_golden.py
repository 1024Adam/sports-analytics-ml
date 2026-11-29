"""Golden (before/after-refactor) digests for baseball Stage 1 / Stage 2 models and predictor."""

from __future__ import annotations

import warnings
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from sports_ml.config import get_settings
from sports_ml.core.registry import ModelMetadata
from sports_ml.sports.baseball.features import (
    build_baseball_stage1_game_features,
    build_baseball_stage2_batter_features,
    build_baseball_stage2_pitcher_features,
)
from sports_ml.sports.baseball.models import (
    BaseballMatchupPredictor,
    BaseballStage1BacktestResult,
    Stage1BaseballGameModel,
    Stage2BaseballPlayerModel,
    build_and_persist_baseball_gold_features,
    reconcile_baseball_stage2_projections,
    run_baseball_stage1_walk_forward_backtest,
)
from tests.golden.digest import digest
from tests.sports.baseball.test_baseball_features import _build_synthetic_baseball_silver_tables
from tests.sports.baseball.test_stage1_model import (
    _generate_synthetic_directional_baseball_features,
)

_OPTIONAL_BATTER_COLS = [
    "batting_slot_num",
    "batting_order_slot",
    "is_starter_flag",
    "is_home_flag",
    "stage1_team_expected_runs",
    "batter_platoon_woba",
    "batter_iso_shrunk",
    "batter_k_pct_shrunk",
    "batter_bb_pct_shrunk",
    "batter_hr_per_pa_shrunk",
    "opp_sp_xfip_shrunk",
    "opp_sp_k_pct_shrunk",
    "opp_sp_bb_pct_shrunk",
    "venue_run_factor",
    "venue_hr_factor_batter",
]
_OPTIONAL_PITCHER_COLS = [
    "sp_expected_outs_ceiling",
    "sp_xfip_shrunk",
    "sp_k_pct_shrunk",
    "sp_bb_pct_shrunk",
    "sp_whip_shrunk",
    "opp_lineup_platoon_k_pct",
    "opp_lineup_platoon_bb_pct",
    "stage1_opp_expected_runs",
    "venue_run_factor",
]


def _with_market(df: pl.DataFrame, *, probs: bool) -> pl.DataFrame:
    p_home = pl.col("elo_home_win_prob").clip(0.05, 0.95)
    p_draw = pl.col("elo_draw_prob")
    out = df.with_columns(
        (p_home * 0.98).alias("market_prob_home"),
        p_draw.alias("market_prob_draw"),
        (1.0 - p_home * 0.98 - p_draw).alias("market_prob_away"),
        (1.0 / (p_home * 0.98 + 0.03)).alias("market_home_decimal_odds"),
        (1.0 / (p_draw + 0.12)).alias("market_draw_decimal_odds"),
        (1.0 / (1.03 - p_home * 0.98 - p_draw)).alias("market_away_decimal_odds"),
    )
    if not probs:
        out = out.drop("market_prob_home", "market_prob_draw", "market_prob_away")
    return out


def _backtest_summary(res: BaseballStage1BacktestResult) -> dict[str, Any]:
    return {
        "oof": res.oof_predictions,
        "mlb": res.mlb_benchmark_report.model_dump() if res.mlb_benchmark_report else None,
        "npb": res.npb_benchmark_report.model_dump() if res.npb_benchmark_report else None,
        "dnb": res.npb_dnb_log_loss,
        "audits": res.fold_audits,
    }


def test_golden_stage1_fit_predict() -> None:
    df = _generate_synthetic_directional_baseball_features(n_mlb=60, n_npb=50)
    mlb_only = df.filter(pl.col("league") == "MLB")
    npb_only = df.filter(pl.col("league") == "NPB")
    outputs: list[Any] = []
    for train, val, target in (
        (df.head(85), df.slice(85, 25), df.tail(25)),
        (df.head(90), None, df.tail(30)),
        (df.head(3), None, df.tail(10)),
        (mlb_only.head(50), None, mlb_only.tail(10)),
        (npb_only.head(40), None, npb_only.tail(10)),
        (df.drop("home_runs", "away_runs").head(85), df.slice(85, 25), df.tail(20)),
        (df.drop("home_win", "outcome_1x2").head(85), df.slice(85, 25), df.tail(20)),
    ):
        model = Stage1BaseballGameModel()
        model.fit(train, val) if val is not None else model.fit(train)
        outputs.append((model.is_fitted, model.feature_columns, model.predict(target)))
    outputs.append(
        Stage1BaseballGameModel.resolve_feature_columns(
            df.select("league", "home_runs", "diff_elo_pre", "home_sp_xfip_shrunk")
        )
    )
    assert digest(outputs) == "66200cd251b184a6"


def test_golden_stage1_walk_forward_backtest() -> None:
    df = _generate_synthetic_directional_baseball_features(n_mlb=80, n_npb=60)
    results = [
        _backtest_summary(
            run_baseball_stage1_walk_forward_backtest(df, n_splits=3, min_train_groups=20)
        ),
        _backtest_summary(
            run_baseball_stage1_walk_forward_backtest(
                _with_market(df, probs=True), n_splits=2, min_train_groups=20
            )
        ),
        _backtest_summary(
            run_baseball_stage1_walk_forward_backtest(
                _with_market(df, probs=False), n_splits=2, min_train_groups=20
            )
        ),
        _backtest_summary(
            run_baseball_stage1_walk_forward_backtest(
                df.filter(pl.col("league") == "MLB").drop("outcome_1x2"),
                n_splits=2,
                min_train_groups=20,
                calibration_method="isotonic",
            )
        ),
    ]
    assert digest(results) == "b5365736e5dc45d6"
    with pytest.raises(ValueError, match="Insufficient unique timestamps"):
        run_baseball_stage1_walk_forward_backtest(df.head(3), min_train_groups=20)


def _stage2_inputs() -> tuple[pl.DataFrame, pl.DataFrame]:
    games_df, team_df, pitcher_df, batter_df = _build_synthetic_baseball_silver_tables()
    s1_df = build_baseball_stage1_game_features(games_df, team_df, pitcher_df, batter_df)
    s2_bat = build_baseball_stage2_batter_features(games_df, batter_df, s1_df)
    s2_pit = build_baseball_stage2_pitcher_features(games_df, pitcher_df, s1_df)
    return s2_bat, s2_pit


def test_golden_stage2_predict_batters_and_pitchers() -> None:
    s2_bat, s2_pit = _stage2_inputs()
    model = Stage2BaseballPlayerModel(gbdt_blend_weight=0.35)
    model.fit(s2_bat, s2_pit)
    slot9 = s2_bat.head(3).with_columns(
        pl.lit(9, dtype=pl.Int8).alias("batting_order_slot"),
        pl.lit(9.0, dtype=pl.Float64).alias("batting_slot_num"),
        pl.lit(0.0, dtype=pl.Float64).alias("is_starter_flag"),
        pl.lit(0.0, dtype=pl.Float64).alias("is_home_flag"),
    )
    bat_stripped = s2_bat.drop(_OPTIONAL_BATTER_COLS, strict=False)
    bat_slot_only = s2_bat.drop(["batting_slot_num"])
    pit_stripped = s2_pit.drop(_OPTIONAL_PITCHER_COLS, strict=False)
    batter_only = Stage2BaseballPlayerModel().fit(s2_bat)
    results = [
        model.predict_batters(s2_bat),
        model.predict_batters(slot9),
        model.predict_batters(bat_stripped),
        model.predict_batters(bat_slot_only),
        model.predict_batters(s2_bat.head(0)),
        model.predict_pitchers(s2_pit),
        model.predict_pitchers(pit_stripped),
        model.predict_pitchers(s2_pit.head(0)),
        batter_only.predict_batters(s2_bat),
        batter_only.predict_pitchers(s2_pit),
        model.predict(s2_bat),
        model.batter_feature_columns,
        model.pitcher_feature_columns,
    ]
    assert digest(results) == "1a4bf696c7fc4bd8"
    with pytest.raises(RuntimeError, match="must be fitted"):
        Stage2BaseballPlayerModel().predict_batters(s2_bat)
    with pytest.raises(RuntimeError, match="must be fitted"):
        Stage2BaseballPlayerModel().predict_pitchers(s2_pit)


def _predictor(tmp_path: Path) -> BaseballMatchupPredictor:
    settings = get_settings(root_dir=tmp_path)
    silver_dir = settings.paths.silver_dir / "baseball"
    silver_dir.mkdir(parents=True)
    games_df, team_df, pitcher_df, batter_df = _build_synthetic_baseball_silver_tables()
    games_df.write_parquet(silver_dir / "games.parquet")
    team_df.write_parquet(silver_dir / "team_game_logs.parquet")
    pitcher_df.write_parquet(silver_dir / "pitcher_game_logs.parquet")
    batter_df.write_parquet(silver_dir / "batter_game_logs.parquet")
    s1_df, s2_bat, s2_pit = build_and_persist_baseball_gold_features(settings)
    stage1 = Stage1BaseballGameModel().fit(s1_df)
    stage2 = Stage2BaseballPlayerModel().fit(s2_bat, s2_pit)
    metadata = ModelMetadata(
        sport="baseball",
        model_version="golden",
        stage1_feature_columns=[],
        stage1_feature_dtypes={},
        schema_sha256="x",
        min_event_date="2025-05-01",
        max_event_date="2025-08-12",
        total_events=5,
        git_commit_sha="deadbeef",
        validation_metrics={},
    )
    return BaseballMatchupPredictor(
        metadata=metadata, stage1_model=stage1, stage2_model=stage2, settings=settings
    )


def test_golden_predict_matchup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    warnings.filterwarnings("ignore")
    # `unique(keep="last")` is unordered by default, which makes the lineup (slot) choice in
    # the player-projection path non-deterministic between runs.
    original_unique = pl.DataFrame.unique

    def _ordered_unique(self: pl.DataFrame, *args: Any, **kwargs: Any) -> pl.DataFrame:
        kwargs.setdefault("maintain_order", True)
        return original_unique(self, *args, **kwargs)

    monkeypatch.setattr(pl.DataFrame, "unique", _ordered_unique)
    predictor = _predictor(tmp_path)
    preds = [
        predictor.predict_matchup("LAD", "SDP", date(2025, 5, 2), include_players=True),
        predictor.predict_matchup("LAD", "SDP", date(2025, 5, 3), event_seq=2),
        predictor.predict_matchup("HAN", "YOM", date(2025, 8, 12), include_players=True),
        predictor.predict_matchup(
            "HAN", "YOM", date(2025, 9, 1), league="NPB", persist_ledger=False
        ),
        predictor.predict_matchup("SDP", "LAD", date(2025, 6, 1), include_players=True),
        predictor.predict_matchup("LAD", "SDP", date(2025, 5, 4), league="MLB", offline=True),
    ]
    dumped = [p.model_dump() for p in preds]
    ledger = pl.read_parquet(
        predictor.settings.paths.predictions_dir / "baseball_predictions.parquet"
    )
    assert digest([dumped, ledger.drop("predicted_at_utc")]) == "bb15516e8551f7ff"

    no_stage2 = BaseballMatchupPredictor(
        metadata=predictor.metadata,
        stage1_model=predictor.stage1_model,
        stage2_model=None,
        settings=predictor.settings,
    )
    with pytest.raises(ValueError, match="include-stage2"):
        no_stage2.predict_matchup("LAD", "SDP", date(2025, 5, 2), include_players=True)


def test_golden_stage1_default_branches_without_optional_columns() -> None:
    df = _generate_synthetic_directional_baseball_features(n_mlb=60, n_npb=50)
    drop_sets = [
        ["diff_elo_pre"],
        ["diff_elo_pre", "elo_diff_pre"],
        ["diff_sp_xfip_edge", "diff_lineup_platoon_woba", "diff_bp_xfip_edge", "venue_run_factor"],
        [
            "home_sp_xfip_shrunk",
            "away_sp_xfip_shrunk",
            "home_lineup_platoon_woba",
            "away_lineup_platoon_woba",
            "league",
        ],
    ]
    outputs: list[Any] = []
    for drop in drop_sets:
        stripped = df.drop(drop, strict=False)
        model = Stage1BaseballGameModel()
        model.fit(stripped.head(85), stripped.slice(85, 25))
        outputs.append((model.feature_columns, model.predict(stripped.tail(20))))
    assert digest(outputs) == "7d6085186eaad23a"


def _reconcile_inputs() -> tuple[pl.DataFrame, pl.DataFrame]:
    s2_bat, s2_pit = _stage2_inputs()
    bat = s2_bat.with_row_index("i").with_columns(
        (pl.col("i") * 0.1 + 0.3).alias("proj_runs"),
        (pl.col("i") * 0.07 + 0.2).alias("proj_rbi"),
        (pl.col("i") * 0.2 + 0.8).alias("proj_total_bases"),
    )
    pit = s2_pit.with_row_index("i").with_columns(
        (pl.col("i") * 0.5 + 10.0).alias("proj_outs_pitched"),
        (pl.col("i") * 0.3 + 1.5).alias("proj_er"),
    )
    return bat, pit


def test_golden_reconcile_stage2_projections() -> None:
    bat, pit = _reconcile_inputs()
    bat_raw = bat.with_columns(
        (pl.col("proj_runs") * 1.5).alias("_raw_proj_runs"),
        (pl.col("proj_rbi") * 1.5).alias("_raw_proj_rbi"),
        (pl.col("proj_total_bases") * 1.5).alias("_raw_proj_tb"),
    )
    pit_raw = pit.with_columns((pl.col("proj_er") * 1.5).alias("_raw_proj_er"))
    results = [
        reconcile_baseball_stage2_projections(bat, pit),
        reconcile_baseball_stage2_projections(bat, pit, gamma=0.0),
        reconcile_baseball_stage2_projections(bat, pit, gamma=1.0, rbi_per_run_ratio=0.8),
        reconcile_baseball_stage2_projections(bat_raw, pit_raw),
        reconcile_baseball_stage2_projections(bat.drop("stage1_team_expected_runs"), None),
        reconcile_baseball_stage2_projections(
            bat.head(0), pit.drop("stage1_opp_expected_runs", strict=False)
        ),
        reconcile_baseball_stage2_projections(pl.DataFrame(), pit.head(0)),
    ]
    assert digest(results) == "5bb55dbfc0dd1714"
    with pytest.raises(ValueError, match="gamma must be in"):
        reconcile_baseball_stage2_projections(bat, pit, gamma=1.5)
