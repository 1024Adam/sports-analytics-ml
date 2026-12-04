"""CLI validation tests for watched-slate email delivery."""

from __future__ import annotations

import re

import pytest
from typer.testing import CliRunner

from sports_ml.cli.app import app


def test_email_requires_watched_today() -> None:
    result = CliRunner().invoke(app, ["predict", "--email"])
    assert result.exit_code != 0
    output = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    output = output.replace("│", " ")
    assert "--email requires --watched --today" in " ".join(output.split())


def test_missing_smtp_settings_fail_before_work(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SPORTS_ML_SMTP_HOST", raising=False)
    monkeypatch.delenv("SPORTS_ML_SMTP_PORT", raising=False)
    monkeypatch.delenv("SPORTS_ML_SMTP_USER", raising=False)
    monkeypatch.delenv("SPORTS_ML_SMTP_PASSWORD", raising=False)
    monkeypatch.delenv("SPORTS_ML_EMAIL_FROM", raising=False)
    monkeypatch.delenv("SPORTS_ML_EMAIL_TO", raising=False)
    result = CliRunner().invoke(app, ["predict", "--watched", "--today", "--email", "--offline"])
    assert result.exit_code != 0
    assert "SPORTS_ML_SMTP_HOST" in result.output
