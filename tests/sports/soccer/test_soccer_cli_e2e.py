"""End-to-end offline CLI integration test for `--sport soccer` (`test_soccer_cli_e2e.py`)."""

from __future__ import annotations

from pathlib import Path

import pytest
from rich.console import Console
from typer.testing import CliRunner

import sports_ml.cli.context as cli_context
from sports_ml.cli import app
from tests.fixtures.soccer import write_offline_soccer_fixtures

runner = CliRunner()


def test_soccer_cli_end_to_end_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run ingest -> features -> train -> backtest -> predict -> score-predictions for soccer."""
    monkeypatch.setattr(cli_context, "console", Console(width=300))
    monkeypatch.setenv("SPORTS_ML_ROOT_DIR", str(tmp_path))
    write_offline_soccer_fixtures(tmp_path / "data" / "raw")

    # 1. Ingest offline
    r_ingest = runner.invoke(app, ["ingest", "--sport", "soccer", "--offline"])
    assert r_ingest.exit_code == 0, r_ingest.output
    assert "Ingestion complete" in r_ingest.output

    # 2. Features build
    r_feat = runner.invoke(app, ["features", "build", "--sport", "soccer"])
    assert r_feat.exit_code == 0, r_feat.output
    assert "Gold features built" in r_feat.output

    # 3. Train Stage 1 + Stage 2
    r_train = runner.invoke(app, ["train", "--sport", "soccer", "--include-stage2"])
    assert r_train.exit_code == 0, r_train.output
    assert "Trained & saved soccer model bundle" in r_train.output

    # 4. Backtest Stage 1 + Stage 2
    r_bt = runner.invoke(app, ["backtest", "--sport", "soccer", "--stage", "all", "--splits", "2"])
    assert r_bt.exit_code == 0, r_bt.output
    assert "Walk-Forward Backtest (SOCCER 1X2" in r_bt.output

    # 5. Predict Stage 1 only (on a completed match date so score-predictions can evaluate it)
    r_pred_s1 = runner.invoke(
        app,
        [
            "predict",
            "--sport",
            "soccer",
            "--date",
            "2024-08-20",
            "--matchup",
            "MCI@ARS",
            "--offline",
        ],
    )
    assert r_pred_s1.exit_code == 0, r_pred_s1.output
    assert "Stage 1 — Calibrated EPL 3-Way (1X2)" in r_pred_s1.output
    assert "Date" in r_pred_s1.output
    assert "Matchup" in r_pred_s1.output
    assert "Prediction" in r_pred_s1.output
    assert "P(Away)" in r_pred_s1.output
    assert "P(Home)" in r_pred_s1.output
    assert "P(Draw)" in r_pred_s1.output
    assert "Mkt 1X2 (Edge)" not in r_pred_s1.output
    assert "E[G] A/H" not in r_pred_s1.output
    assert "Lineup Status" not in r_pred_s1.output

    r_pred_verbose = runner.invoke(
        app,
        [
            "predict",
            "--sport",
            "soccer",
            "--date",
            "2024-08-20",
            "--matchup",
            "MCI@ARS",
            "--verbose",
            "--offline",
        ],
    )
    assert r_pred_verbose.exit_code == 0, r_pred_verbose.output
    assert "Expected Goals (A-H)" in r_pred_verbose.output
    assert "Lineups (A-H)" in r_pred_verbose.output

    # 6. Predict Stage 1 + Stage 2 (--include-players)
    r_pred_s2 = runner.invoke(
        app,
        [
            "predict",
            "--sport",
            "soccer",
            "--date",
            "2024-10-05",
            "--matchup",
            "MCI@ARS",
            "--include-players",
            "--offline",
        ],
    )
    assert r_pred_s2.exit_code == 0, r_pred_s2.output
    assert "Stage 2 — EPL Player Projections" in r_pred_s2.output
    assert "Goalkeepers" in r_pred_s2.output

    # 7. Predict next game and next N games for a team (--team ARS, --games 2)
    r_team_1 = runner.invoke(
        app,
        ["predict", "--sport", "soccer", "--team", "ARS", "--offline"],
    )
    assert r_team_1.exit_code == 0, r_team_1.output
    assert "2024-10-05" in r_team_1.output
    assert "MCI @ ARS" in r_team_1.output
    assert "2024-10-19" not in r_team_1.output

    r_team_2 = runner.invoke(
        app,
        ["predict", "--sport", "soccer", "--team", "ARS", "--games", "2", "--offline"],
    )
    assert r_team_2.exit_code == 0, r_team_2.output
    assert "2024-10-05" in r_team_2.output
    assert "2024-10-19" in r_team_2.output
    assert "ARS @ LIV" in r_team_2.output

    # 8. Score predictions ledger against completed Silver matches
    r_score = runner.invoke(app, ["score-predictions", "--sport", "soccer"])
    assert r_score.exit_code == 0, r_score.output
    assert "Live Prediction Ledger Accuracy (SOCCER 1X2)" in r_score.output
    assert "3-Class Log Loss" in r_score.output
