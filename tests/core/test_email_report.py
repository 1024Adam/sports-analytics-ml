"""Offline tests for watched-slate email composition and SMTP delivery."""

from __future__ import annotations

import re
import smtplib
from dataclasses import replace
from datetime import UTC, date, datetime
from email.message import EmailMessage
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from sports_ml.core.errors import UserInputError
from sports_ml.core.watchlist.email import (
    EmailDeliveryError,
    EmailSettings,
    compose_email,
    email_settings_from_env,
    send_email_report,
    validate_timezone,
)
from sports_ml.core.watchlist.watchlist import ScheduledEvent
from sports_ml.core.watchlist.watchlist_saved import SavedPick
from sports_ml.core.watchlist.watchlist_today import (
    EventStatus,
    WatchedGame,
    WatchlistTodayResult,
)


def _settings() -> EmailSettings:
    return EmailSettings(
        host="smtp.example.com",
        port=587,
        user="sender@example.com",
        password="app-secret",
        from_address="sender@example.com",
        to_addresses=("one@example.com", "two@example.com"),
    )


def _result() -> WatchlistTodayResult:
    event = ScheduledEvent(
        sport="hockey",
        league="nhl",
        home_team="COL",
        away_team="VGK",
        game_date=date(2026, 3, 14),
        kickoff_utc=datetime(2026, 3, 15, 3, 30, tzinfo=UTC),
        state="FUT",
        event_id=42,
        event_seq=1,
    )
    prediction = SimpleNamespace(
        away_team="VGK",
        home_team="COL",
        away_win_prob=0.42,
        home_win_prob=0.58,
        draw_prob=None,
    )
    game = WatchedGame(event, (), EventStatus.UPCOMING, prediction=prediction)
    return WatchlistTodayResult(
        day=date(2026, 3, 14),
        window_utc=(datetime(2026, 3, 14, tzinfo=UTC), datetime(2026, 3, 15, tzinfo=UTC)),
        games=[game],
        warnings=["hockey: live sync failed (offline); cached schedules may be incomplete."],
    )


class FakeSMTP:
    def __init__(self) -> None:
        self.started_tls = False
        self.logged_in = False
        self.sent: EmailMessage | None = None
        self.quitted = False

    def ehlo(self) -> None:
        return None

    def starttls(self) -> None:
        self.started_tls = True

    def login(self, user: str, password: str) -> None:
        self.logged_in = True

    def send_message(self, message: EmailMessage) -> None:
        self.sent = message

    def quit(self) -> None:
        self.quitted = True


@pytest.mark.parametrize("machine_timezone", ["America/New_York"], indirect=True)
def test_compose_multipart_matches_console_columns_and_has_headers(machine_timezone: None) -> None:
    message = compose_email(
        _settings(),
        _result(),
        tz=ZoneInfo("America/New_York"),
        now=datetime(2026, 3, 14, 12, 0, tzinfo=UTC),
    )
    assert message["Subject"] == "Watchlist games for 2026-03-14 (1 games)"
    assert message["From"] == "sender@example.com"
    assert message["To"] == "one@example.com, two@example.com"
    assert message["Date"]
    assert message.is_multipart()

    parts = list(message.walk())
    text = next(part for part in parts if part.get_content_type() == "text/plain")
    html = next(part for part in parts if part.get_content_type() == "text/html")
    plain = text.get_content()
    html_text = html.get_content()
    assert "Date / Time (local) | Sport | League | Matchup | Prediction | P(Away)" in plain
    assert "2026-03-14 11:30 PM EDT | hockey" in plain
    assert "VGK" in plain
    assert "live sync failed" in plain
    assert re.findall(r"<th\b[^>]*>([^<]*)</th>", html_text) == [
        "Date / Time (local)",
        "Sport",
        "League",
        "Matchup",
        "Prediction",
        "P(Away)",
        "P(Home)",
    ]
    assert "P(Away)" in html_text
    assert "P(Draw)" not in html_text
    assert "<title>Watchlist games</title>" in html_text
    assert "Your Watchlist Games" in html_text
    assert "1 watchlist game" in html_text
    assert re.search(r"<td\b[^>]*>2026-03-14 11:30 PM EDT</td>", html_text)
    assert "app-secret" not in plain
    assert "app-secret" not in html_text
    assert "11:30 PM EDT" in plain and "11:30 PM EDT" in html_text


@pytest.mark.parametrize("draw", [None, 0.15])
def test_html_preserves_rows_and_escapes_historical_notes_and_warnings(
    draw: float | None,
) -> None:
    result = _result()
    event = replace(
        result.games[0].event,
        sport="baseball",
        league="npb",
        event_id=43,
        event_seq=2,
        state="FINAL",
    )
    result.games.append(
        WatchedGame(
            event,
            (),
            EventStatus.FINAL,
            saved=SavedPick(
                {
                    "away_win_prob": 0.4,
                    "home_win_prob": 0.6 if draw is None else 0.45,
                    "draw_prob": draw,
                    "predicted_at_utc": datetime(2026, 3, 14, 12, tzinfo=UTC),
                }
            ),
        )
    )
    result.games[0].note = 'Lineup <pending> & "unconfirmed"'
    result.warnings = ["Source <script>alert(1)</script> & cached"]
    message = compose_email(_settings(), result, tz=ZoneInfo("America/New_York"))
    plain_part = message.get_body(preferencelist=("plain",))
    html_part = message.get_body(preferencelist=("html",))
    assert plain_part is not None and html_part is not None
    plain = plain_part.get_content()
    markup = html_part.get_content()
    assert len(re.findall(r"<td\b", markup.split('<table id="games"')[1].split("</table>")[0])) == (
        2 * (8 if draw is not None else 7)
    )
    assert ("P(Draw)" in markup) == (draw is not None)
    for text in ("VGK @ COL (G2)", "COL (saved)", "FINAL", "historical"):
        assert text in markup and text in plain
    assert "Game notes" in markup
    assert "FINAL — FINAL" not in markup
    assert "Lineup &lt;pending&gt; &amp; &quot;unconfirmed&quot;" in markup
    assert "&lt;script&gt;alert(1)&lt;/script&gt; &amp; cached" in markup
    assert "<script>" not in markup
    assert "Lineup <pending>" in plain


def test_duplicate_marker_and_force(tmp_path: Path) -> None:
    fake = FakeSMTP()
    assert send_email_report(
        _settings(),
        _result(),
        tmp_path,
        tz=ZoneInfo("America/New_York"),
        smtp_factory=lambda **kwargs: fake,
    )
    assert fake.started_tls and fake.logged_in
    assert fake.sent is not None
    assert not send_email_report(
        _settings(),
        _result(),
        tmp_path,
        tz=ZoneInfo("America/New_York"),
        smtp_factory=lambda **kwargs: fake,
    )
    assert send_email_report(
        _settings(),
        _result(),
        tmp_path,
        tz=ZoneInfo("America/New_York"),
        force=True,
        smtp_factory=lambda **kwargs: fake,
    )


def test_failed_send_has_no_marker(tmp_path: Path) -> None:
    class FailingSMTP(FakeSMTP):
        def login(self, user: str, password: str) -> None:
            raise smtplib.SMTPAuthenticationError(535, b"authentication rejected")

    smtp = FailingSMTP()
    with pytest.raises(EmailDeliveryError, match="SMTP delivery failed"):
        send_email_report(
            _settings(),
            _result(),
            tmp_path,
            tz=None,
            smtp_factory=lambda **kwargs: smtp,
        )
    assert not list((tmp_path / "email_sent").glob("*.json"))


@pytest.mark.parametrize("force", [False, True])
def test_empty_slate_skips_email_by_default(tmp_path: Path, force: bool) -> None:
    empty = WatchlistTodayResult(day=date(2026, 3, 14), window_utc=(datetime.now(), datetime.now()))
    assert not send_email_report(
        _settings(),
        empty,
        tmp_path,
        tz=None,
        force=force,
        smtp_factory=lambda **kwargs: pytest.fail("SMTP must not be called"),
    )
    assert not list((tmp_path / "email_sent").glob("*.json"))


def test_empty_slate_email_can_be_enabled_explicitly(tmp_path: Path) -> None:
    empty = WatchlistTodayResult(day=date(2026, 3, 14), window_utc=(datetime.now(), datetime.now()))
    fake = FakeSMTP()
    assert send_email_report(
        _settings(),
        empty,
        tmp_path,
        tz=None,
        email_on_empty=True,
        smtp_factory=lambda **kwargs: fake,
    )
    message = fake.sent
    assert message is not None
    body = message.get_body(preferencelist=("plain",))
    assert body is not None
    assert "No watchlist games today" in body.get_content()
    html_part = message.get_body(preferencelist=("html",))
    assert html_part is not None
    assert "No watchlist games today" in html_part.get_content()
    assert '<table id="games"' not in html_part.get_content()


def test_environment_validation_and_timezone() -> None:
    base = {
        "SPORTS_ML_SMTP_HOST": "smtp.gmail.com",
        "SPORTS_ML_SMTP_PORT": "587",
        "SPORTS_ML_SMTP_USER": "sender@gmail.com",
        "SPORTS_ML_SMTP_PASSWORD": "app-password",
        "SPORTS_ML_EMAIL_FROM": "sender@gmail.com",
        "SPORTS_ML_EMAIL_TO": "one@example.com, two@example.com",
    }
    settings = email_settings_from_env(base)
    assert settings.to_addresses == ("one@example.com", "two@example.com")
    assert "SPORTS_ML_SMTP_PASSWORD" not in repr(settings)
    with pytest.raises(UserInputError, match="Missing required"):
        email_settings_from_env({})
    with pytest.raises(UserInputError, match="Invalid SPORTS_ML_TIMEZONE"):
        validate_timezone("Mars/Olympus")
    assert validate_timezone("America/New_York") is not None
