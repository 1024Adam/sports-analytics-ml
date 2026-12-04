"""CLI validation tests for watched-slate email delivery."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from sports_ml.cli.app import app
from sports_ml.cli.commands import predict
from sports_ml.core.watchlist.email import EmailSettings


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


def test_cli_automatically_loads_workspace_env_before_email_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    values = {
        "SPORTS_ML_SMTP_HOST": "smtp.example.com",
        "SPORTS_ML_SMTP_PORT": "587",
        "SPORTS_ML_SMTP_USER": "sender@example.com",
        "SPORTS_ML_SMTP_PASSWORD": "test-only-password",
        "SPORTS_ML_EMAIL_FROM": "sender@example.com",
        "SPORTS_ML_EMAIL_TO": "recipient@example.com",
        "SPORTS_ML_TIMEZONE": "UTC",
    }
    for key in values:
        monkeypatch.delenv(key, raising=False)
    (tmp_path / ".env").write_text(
        "\n".join(f"{key}={value}" for key, value in values.items()), encoding="utf-8"
    )
    dispatched: list[EmailSettings] = []

    def capture_dispatch(**kwargs: Any) -> None:
        settings = kwargs["email_settings"]
        assert isinstance(settings, EmailSettings)
        dispatched.append(settings)

    monkeypatch.setattr(predict, "run_watchlist_predict", capture_dispatch)
    result = CliRunner().invoke(app, ["predict", "--watched", "--today", "--email"])
    assert result.exit_code == 0, result.output
    assert len(dispatched) == 1
    assert dispatched[0].host == "smtp.example.com"
    assert dispatched[0].password == "test-only-password"
    assert "test-only-password" not in result.output
