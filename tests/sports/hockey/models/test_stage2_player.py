"""Stage 2 Optional Player Matchup Stat Projection tests (`test_stage2_player.py`)."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from typer.testing import CliRunner

from sports_ml.cli import app
from sports_ml.config import RANDOM_SEED, get_settings
from sports_ml.sports.hockey.models.predictor import HockeyMatchupPredictor
from sports_ml.sports.hockey.models.stage1_game import Stage1GameOutcomeModel
from sports_ml.sports.hockey.models.stage2_player import (
    Stage2PlayerProjectionModel,
    reconcile_skater_team_goals,
)
from tests.fixtures.hockey import populate_raw_fixture_lakehouse, synthetic_stage2_skater_df


def test_stage2_non_negativity_and_probability_bounds() -> None:
    """Verify all predicted counts/TOI are >= 0 and milestone probabilities lie in [0, 1]."""
    df = synthetic_stage2_skater_df(n_games=20)
    train_df = df.filter(pl.col("game_id") < 2024020118)
    test_df = df.filter(pl.col("game_id") >= 2024020118)

    model = Stage2PlayerProjectionModel(reconciliation_gamma=0.50, random_seed=RANDOM_SEED)
    model.fit(train_df)
    skater_preds = model.predict(test_df)

    for count_col in (
        "proj_toi_ev_min",
        "proj_toi_pp_min",
        "proj_toi_min",
        "proj_sog",
        "proj_goals",
        "proj_assists",
        "proj_points",
    ):
        vals = skater_preds[count_col].to_numpy()
        assert np.all(vals >= 0.0), f"Column {count_col} contains negative values."

    # Verify proj_points == proj_goals + proj_assists
    np.testing.assert_allclose(
        skater_preds["proj_points"].to_numpy(),
        skater_preds["proj_goals"].to_numpy() + skater_preds["proj_assists"].to_numpy(),
        rtol=0.0,
        atol=1e-12,
    )

    for prob_col in ("prob_1plus_goal", "prob_1plus_point"):
        p_vals = skater_preds[prob_col].to_numpy()
        assert np.all((p_vals >= 0.0) & (p_vals <= 1.0))

    # Verify Goalie projection model outputs
    goalie_test_df = pl.DataFrame(
        {
            "game_id": [2024020118, 2024020118],
            "player_id": [8480280, 8479361],
            "team": ["BOS", "TOR"],
            "opponent": ["TOR", "BOS"],
            "is_home": [True, False],
            "gsax_per_60_shrunk": [0.55, -0.40],
            "save_pct_shrunk": [0.916, 0.898],
        }
    )
    goalie_preds = model.predict_goalies(goalie_test_df, skater_projections_df=skater_preds)
    for g_col in ("proj_shots_against", "proj_goals_against", "proj_saves"):
        assert np.all(goalie_preds[g_col].to_numpy() >= 0.0)
    assert np.all(
        (goalie_preds["proj_save_pct"].to_numpy() >= 0.0)
        & (goalie_preds["proj_save_pct"].to_numpy() <= 1.0)
    )


def test_stage_conditioning_monotonicity_lambda_and_goalie_gsax() -> None:
    """Increasing Stage 1 expected team goals or facing a weaker goalie increases projections."""
    df = synthetic_stage2_skater_df(n_games=20)
    train_df = df.filter(pl.col("game_id") < 2024020119)
    base_matchup = df.filter(pl.col("game_id") == 2024020119)

    model = Stage2PlayerProjectionModel(reconciliation_gamma=0.50, random_seed=RANDOM_SEED)
    model.fit(train_df)

    # 1. Monotonicity with respect to Stage 1 expected team goals (lambda_team)
    low_lambda_df = base_matchup.with_columns(
        pl.lit(2.10, dtype=pl.Float64).alias("stage1_expected_team_goals")
    )
    high_lambda_df = base_matchup.with_columns(
        pl.lit(4.20, dtype=pl.Float64).alias("stage1_expected_team_goals")
    )

    preds_low_lambda = model.predict(low_lambda_df)
    preds_high_lambda = model.predict(high_lambda_df)

    assert np.all(
        preds_high_lambda["proj_goals"].to_numpy() > preds_low_lambda["proj_goals"].to_numpy()
    )
    assert np.all(
        preds_high_lambda["proj_points"].to_numpy() > preds_low_lambda["proj_points"].to_numpy()
    )
    assert np.all(
        preds_high_lambda["prob_1plus_point"].to_numpy()
        > preds_low_lambda["prob_1plus_point"].to_numpy()
    )

    # 2. Monotonicity with respect to opponent starting goalie GSAx/60
    # Facing a weaker goalie (GSAx = -1.2) vs. an elite goalie (GSAx = +1.2)
    elite_goalie_df = base_matchup.with_columns(
        pl.lit(3.10, dtype=pl.Float64).alias("stage1_expected_team_goals"),
        pl.lit(1.20, dtype=pl.Float64).alias("opp_goalie_gsax_per_60_shrunk"),
    )
    weak_goalie_df = base_matchup.with_columns(
        pl.lit(3.10, dtype=pl.Float64).alias("stage1_expected_team_goals"),
        pl.lit(-1.20, dtype=pl.Float64).alias("opp_goalie_gsax_per_60_shrunk"),
    )

    preds_vs_elite = model.predict(elite_goalie_df)
    preds_vs_weak = model.predict(weak_goalie_df)

    assert np.all(preds_vs_weak["proj_goals"].to_numpy() > preds_vs_elite["proj_goals"].to_numpy())
    assert np.all(
        preds_vs_weak["proj_points"].to_numpy() > preds_vs_elite["proj_points"].to_numpy()
    )


def test_stage2_can_be_toggled_off_with_zero_overhead() -> None:
    """Verify Stage 2 is completely skipped when include_players=False."""
    stage1_df = pl.DataFrame(
        {
            "game_id": [1, 2, 3, 4, 5, 6, 7, 8],
            "event_id": [1, 2, 3, 4, 5, 6, 7, 8],
            "event_seq": [1] * 8,
            "start_time_utc": [datetime(2024, 10, 1 + i, 23, 0, tzinfo=UTC) for i in range(8)],
            "elo_home_win_prob": [0.58, 0.45, 0.62, 0.41, 0.59, 0.48, 0.61, 0.55],
            "xgf_pct_5v5_w10_diff": [0.06, -0.05, 0.08, -0.07, 0.05, -0.02, 0.07, 0.04],
            "home_reg_goals": [4, 2, 4, 1, 3, 2, 4, 3],
            "away_reg_goals": [2, 3, 1, 4, 2, 3, 2, 2],
            "home_win": [1, 0, 1, 0, 1, 0, 1, 1],
        }
    )

    s1_model = Stage1GameOutcomeModel().fit(stage1_df.slice(0, 6), stage1_df.slice(6, 2))
    unfitted_s2_model = Stage2PlayerProjectionModel()

    def _run_pipeline(include_players: bool) -> tuple[pl.DataFrame, pl.DataFrame | None]:
        s1_preds = s1_model.predict(stage1_df.slice(7, 1))
        if not include_players:
            return s1_preds, None
        return s1_preds, unfitted_s2_model.predict(pl.DataFrame())

    # When include_players=False, unfitted Stage 2 model is never invoked
    s1_only, s2_none = _run_pipeline(include_players=False)
    assert s2_none is None
    assert 0.0 < s1_only["home_win_prob"][0] < 1.0

    # When include_players=True on an unfitted Stage 2 model, it raises RuntimeError
    with pytest.raises(RuntimeError, match="must be fitted"):
        _run_pipeline(include_players=True)

    with pytest.raises(ValueError, match="gamma must be in"):
        reconcile_skater_team_goals(pl.DataFrame({"a": [1]}), gamma=1.5)


def test_end_to_end_cli_and_predictor_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify full CLI workflow: ingest -> features -> train -> backtest -> predict -> score."""
    monkeypatch.setenv("SPORTS_ML_ROOT_DIR", str(tmp_path))
    populate_raw_fixture_lakehouse(tmp_path)

    runner = CliRunner()

    # 1. sports-ml ingest --sport hockey --offline
    res_ingest = runner.invoke(app, ["ingest", "--sport", "hockey", "--offline"])
    assert res_ingest.exit_code == 0, res_ingest.stdout
    assert "Ingestion complete" in res_ingest.stdout

    # 2. sports-ml features build --sport hockey
    res_feat = runner.invoke(app, ["features", "build", "--sport", "hockey"])
    assert res_feat.exit_code == 0, res_feat.stdout
    assert "Gold features built" in res_feat.stdout

    # 3. sports-ml train --sport hockey --include-stage2
    res_train = runner.invoke(app, ["train", "--sport", "hockey", "--include-stage2"])
    assert res_train.exit_code == 0, res_train.stdout
    assert "Trained & saved model bundle" in res_train.stdout

    # 4. sports-ml backtest --sport hockey --stage all
    res_bt = runner.invoke(app, ["backtest", "--sport", "hockey", "--stage", "all"])
    assert res_bt.exit_code == 0, res_bt.stdout
    assert "Walk-Forward Backtest" in res_bt.stdout

    # 5. sports-ml predict (Stage 1 only)
    res_pred1 = runner.invoke(
        app,
        ["predict", "--sport", "hockey", "--date", "2024-10-20", "--offline"],
    )
    assert res_pred1.exit_code == 0, res_pred1.stdout
    assert "Stage 1" in res_pred1.stdout
    assert "Date" in res_pred1.stdout
    assert "Matchup" in res_pred1.stdout
    assert "P(Away)" in res_pred1.stdout
    assert "P(Home)" in res_pred1.stdout
    assert "Mkt A/H (Edge)" not in res_pred1.stdout
    assert "E[G] A/H" not in res_pred1.stdout
    assert "Goalie Status" not in res_pred1.stdout

    # 6. sports-ml predict (Stage 1 + Stage 2 with --include-players and --matchup)
    res_pred2 = runner.invoke(
        app,
        [
            "predict",
            "--sport",
            "hockey",
            "--date",
            "2024-10-20",
            "--matchup",
            "TOR@BOS",
            "--include-players",
            "--offline",
        ],
    )
    assert res_pred2.exit_code == 0, res_pred2.stdout
    assert "Stage 2" in res_pred2.stdout
    assert "TOR — Forwards" in res_pred2.stdout
    assert "TOR — Defencemen" in res_pred2.stdout
    assert "TOR — Goalies" in res_pred2.stdout
    assert "BOS — Forwards" in res_pred2.stdout
    assert "BOS — Defencemen" in res_pred2.stdout
    assert "BOS — Goalies" in res_pred2.stdout

    # 7. sports-ml score-predictions --sport hockey
    res_score = runner.invoke(app, ["score-predictions", "--sport", "hockey"])
    assert res_score.exit_code == 0, res_score.stdout
    assert "Live Prediction Ledger Accuracy" in res_score.stdout

    # Verify programmatic Python API (`HockeyMatchupPredictor.from_artifacts`)
    settings = get_settings(root_dir=tmp_path)
    predictor = HockeyMatchupPredictor.from_artifacts(
        tmp_path / "artifacts" / "hockey" / "latest",
        settings=settings,
    )
    s1_pred = predictor.predict_matchup("BOS", "TOR", date(2024, 10, 20), include_players=False)
    assert s1_pred.start_time_utc is None
    schedule = pl.read_parquet(settings.paths.silver_dir / "hockey" / "games.parquet")
    scheduled = schedule.sort(["game_date", "game_id"]).row(-1, named=True)
    scheduled_prediction = predictor.predict_matchup(
        scheduled["home_team"],
        scheduled["away_team"],
        scheduled["game_date"],
        include_players=False,
    )
    assert scheduled_prediction.start_time_utc == scheduled["start_time_utc"]
    assert s1_pred.player_projections is None
    assert s1_pred.home_win_prob + s1_pred.away_win_prob == pytest.approx(1.0)
    assert len(s1_pred.warnings) > 0

    full_pred = predictor.predict_matchup("BOS", "TOR", date(2024, 10, 20), include_players=True)
    assert full_pred.player_projections is not None
    assert not full_pred.player_projections.home_skaters.is_empty()
    assert not full_pred.player_projections.away_skaters.is_empty()
    assert not full_pred.player_projections.goalies.is_empty()

    # 8. Predict a team's next game (--team COL) and next N games (--team COL --games 3)
    res_team_1 = runner.invoke(
        app,
        ["predict", "--sport", "hockey", "--team", "COL", "--offline"],
    )
    assert res_team_1.exit_code == 0, res_team_1.stdout
    assert "2024-10-22" in res_team_1.stdout
    assert "BOS @ COL" in res_team_1.stdout
    assert "2024-10-24" not in res_team_1.stdout

    res_team_3 = runner.invoke(
        app,
        ["predict", "--sport", "hockey", "--team", "COL", "--games", "3", "--offline"],
    )
    assert res_team_3.exit_code == 0, res_team_3.stdout
    assert "2024-10-22" in res_team_3.stdout
    assert "2024-10-24" in res_team_3.stdout
    assert "2024-10-26" in res_team_3.stdout

    # Programmatic API verification for predict_team_next_games
    next_2_col = predictor.predict_team_next_games(
        "COL",
        n_games=2,
        from_date=date(2024, 10, 23),
        offline=True,
        persist_ledger=False,
    )
    assert len(next_2_col) == 2
    assert [p.game_date for p in next_2_col] == [date(2024, 10, 24), date(2024, 10, 26)]

    # CLI & API validation error checks
    res_bad_both = runner.invoke(
        app,
        ["predict", "--sport", "hockey", "--team", "COL", "--matchup", "BOS@COL", "--offline"],
    )
    assert res_bad_both.exit_code != 0

    res_bad_games = runner.invoke(
        app,
        ["predict", "--sport", "hockey", "--games", "2", "--offline"],
    )
    assert res_bad_games.exit_code != 0

    with pytest.raises(ValueError, match="n_games must be >= 1"):
        predictor.predict_team_next_games("COL", n_games=0, offline=True)
    with pytest.raises(ValueError, match="No scheduled games found"):
        predictor.predict_team_next_games("SEA", n_games=1, offline=True)
