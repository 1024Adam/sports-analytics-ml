"""End-to-end offline CLI integration tests for `--sport baseball` (`MLB` & `NPB`)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rich.console import Console
from typer.testing import CliRunner

import sports_ml.cli.context as cli_context
from sports_ml.cli import app
from tests.fixtures.baseball import seed_offline_baseball_raw_cache

runner = CliRunner()


def test_baseball_cli_end_to_end_mlb_and_npb(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """Run offline E2E CLI workflow: ingest -> features -> train -> backtest -> predict -> score."""
    monkeypatch.setattr(cli_context, "console", Console(width=300))
    monkeypatch.setenv("SPORTS_ML_ROOT_DIR", str(tmp_path))
    seed_offline_baseball_raw_cache(tmp_path / "data" / "raw")

    # 1. Ingest MLB + NPB offline
    res_ing = runner.invoke(app, ["ingest", "--sport", "baseball", "--league", "all", "--offline"])
    assert res_ing.exit_code == 0, res_ing.output
    assert "Ingestion complete" in res_ing.output

    # 2. Build Gold features
    res_feat = runner.invoke(app, ["features", "build", "--sport", "baseball", "--league", "all"])
    assert res_feat.exit_code == 0, res_feat.output
    assert "Gold features built" in res_feat.output

    # 3. Train Stage 1 + Stage 2
    res_train = runner.invoke(
        app, ["train", "--sport", "baseball", "--league", "all", "--include-stage2"]
    )
    assert res_train.exit_code == 0, res_train.output
    assert "Trained & saved baseball model bundle" in res_train.output

    # 4. Walk-forward Backtest (Stage 1 + Stage 2)
    res_bt = runner.invoke(
        app,
        ["backtest", "--sport", "baseball", "--league", "all", "--stage", "all", "--splits", "2"],
    )
    assert res_bt.exit_code == 0, res_bt.output
    assert "Walk-Forward Backtest (BASEBALL MLB 2-Way" in res_bt.output
    assert "Walk-Forward Backtest (BASEBALL NPB 3-Way" in res_bt.output

    # 5. Predict MLB matchup with Stage 2 players on a completed date (for ledger scoring)
    res_pred_mlb = runner.invoke(
        app,
        [
            "predict",
            "--sport",
            "baseball",
            "--league",
            "mlb",
            "--date",
            "2025-05-05",
            "--matchup",
            "SDP@LAD",
            "--include-players",
            "--offline",
        ],
    )
    assert res_pred_mlb.exit_code == 0, res_pred_mlb.output
    assert "SDP @ LAD" in res_pred_mlb.output
    assert all(
        column in res_pred_mlb.output
        for column in ("Date", "Matchup", "Prediction", "P(Away)", "P(Home)")
    )
    assert "League" not in res_pred_mlb.output
    assert "P(Draw)" not in res_pred_mlb.output
    assert "E[Runs A-H]" not in res_pred_mlb.output
    assert "Starting Pitchers (SP)" in res_pred_mlb.output

    # 6. Predict NPB matchup with Stage 2 players and --team next games
    res_pred_npb = runner.invoke(
        app,
        [
            "predict",
            "--sport",
            "baseball",
            "--league",
            "npb",
            "--date",
            "2025-05-05",
            "--matchup",
            "YOM@HAN",
            "--include-players",
            "--verbose",
            "--offline",
        ],
    )
    assert res_pred_npb.exit_code == 0, res_pred_npb.output
    assert "YOM @ HAN" in res_pred_npb.output
    assert "Prediction" in res_pred_npb.output
    assert "P(Draw)" in res_pred_npb.output
    assert "P(Home DNB)" in res_pred_npb.output
    assert "Expected Runs (A-H)" in res_pred_npb.output
    assert "Starters (A-H)" in res_pred_npb.output

    res_pred_team = runner.invoke(
        app,
        [
            "predict",
            "--sport",
            "baseball",
            "--team",
            "HAN",
            "--games",
            "2",
            "--offline",
        ],
    )
    assert res_pred_team.exit_code == 0, res_pred_team.output

    # 7. Score the live baseball prediction ledger against completed Silver games
    res_score = runner.invoke(app, ["score-predictions", "--sport", "baseball"])
    assert res_score.exit_code == 0, res_score.output
    assert "Live Prediction Ledger Accuracy (BASEBALL" in res_score.output
    assert datetime(2025, 5, 5, tzinfo=UTC).year == 2025
