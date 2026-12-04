"""CLI validation tests for watched-slate email delivery."""

from __future__ import annotations

import re
import smtplib
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from sports_ml.cli.app import app
from sports_ml.cli.commands import predict
from sports_ml.core.watchlist.email import EmailSettings


def _plain_error(output: str) -> str:
    output = re.sub(r"\x1b\[[0-9;]*m", "", output)
    return " ".join(output.replace("│", " ").split())


def test_email_requires_watched_today() -> None:
    result = CliRunner().invoke(app, ["predict", "--email"])
    assert result.exit_code != 0
    assert "--email requires --watchlist --today" in _plain_error(result.output)


def test_missing_smtp_settings_fail_before_work(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SPORTS_ML_SMTP_HOST", raising=False)
    monkeypatch.delenv("SPORTS_ML_SMTP_PORT", raising=False)
    monkeypatch.delenv("SPORTS_ML_SMTP_USER", raising=False)
    monkeypatch.delenv("SPORTS_ML_SMTP_PASSWORD", raising=False)
    monkeypatch.delenv("SPORTS_ML_EMAIL_FROM", raising=False)
    monkeypatch.delenv("SPORTS_ML_EMAIL_TO", raising=False)
    result = CliRunner().invoke(app, ["predict", "--watchlist", "--today", "--email", "--offline"])
    assert result.exit_code != 0
    assert "SPORTS_ML_SMTP_HOST" in result.output


@pytest.mark.parametrize(
    ("flags", "expected"),
    [([], False), (["--email-on-empty"], True), (["--no-email-on-empty"], False)],
)
def test_cli_automatically_loads_workspace_env_before_email_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flags: list[str], expected: bool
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
    dispatched: list[tuple[EmailSettings, bool]] = []

    def capture_dispatch(**kwargs: Any) -> None:
        settings = kwargs["email_settings"]
        assert isinstance(settings, EmailSettings)
        dispatched.append((settings, kwargs["email_on_empty"]))

    monkeypatch.setattr(predict, "run_watchlist_predict", capture_dispatch)
    result = CliRunner().invoke(app, ["predict", "--watchlist", "--today", "--email", *flags])
    assert result.exit_code == 0, result.output
    assert len(dispatched) == 1
    assert dispatched[0][0].host == "smtp.example.com"
    assert dispatched[0][0].password == "test-only-password"
    assert dispatched[0][1] is expected
    assert "test-only-password" not in result.output


@pytest.mark.parametrize("flag", ["--email-on-empty", "--no-email-on-empty"])
def test_empty_email_flags_require_email(flag: str) -> None:
    result = CliRunner().invoke(app, ["predict", "--watchlist", "--today", flag])
    assert result.exit_code != 0
    assert "require --email" in _plain_error(result.output)


def test_empty_watchlist_skips_email_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SPORTS_ML_ROOT_DIR", str(tmp_path))
    monkeypatch.setenv("SPORTS_ML_WATCHLIST_FILE", str(tmp_path / "watchlist.toml"))
    for key, value in {
        "SPORTS_ML_SMTP_HOST": "smtp.example.com",
        "SPORTS_ML_SMTP_PORT": "587",
        "SPORTS_ML_SMTP_USER": "sender@example.com",
        "SPORTS_ML_SMTP_PASSWORD": "test-only-password",
        "SPORTS_ML_EMAIL_FROM": "sender@example.com",
        "SPORTS_ML_EMAIL_TO": "recipient@example.com",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(smtplib, "SMTP", lambda *a, **k: pytest.fail("SMTP must not be used"))
    result = CliRunner().invoke(
        app, ["predict", "--watchlist", "--today", "--email", "--force-email"]
    )
    assert result.exit_code == 0, result.output
    assert not list((tmp_path / "data" / "predictions" / "email_sent").glob("*.json"))
