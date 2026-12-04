"""Sport-agnostic watchlist-slate email composition, SMTP delivery, and sent markers."""

from __future__ import annotations

import hashlib
import html
import json
import os
import smtplib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, tzinfo
from email.message import EmailMessage
from email.utils import format_datetime
from pathlib import Path
from typing import Protocol
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from sports_ml.core.data.locks import file_lock
from sports_ml.core.data.tables import write_text_atomic
from sports_ml.core.errors import UserInputError
from sports_ml.core.formatting import format_game_start
from sports_ml.core.watchlist.watchlist_today import EventStatus, WatchlistTodayResult


class EmailDeliveryError(RuntimeError):
    """A watchlist-slate email could not be delivered over SMTP."""


@dataclass(frozen=True)
class EmailSettings:
    host: str
    port: int
    user: str
    password: str = field(repr=False)
    from_address: str
    to_addresses: tuple[str, ...]


@dataclass(frozen=True)
class EmailRow:
    date: str
    time: str
    sport: str
    league: str
    matchup: str
    prediction: str
    away: float | None
    home: float | None
    draw: float | None
    status: str
    note: str


def validate_timezone(value: str | None) -> tzinfo | None:
    """Validate an IANA timezone name, or return `None` for the machine timezone."""
    if value is None or not value.strip():
        env_value = os.environ.get("SPORTS_ML_TIMEZONE")
        value = env_value.strip() if env_value else None
    if value is None:
        return None
    try:
        return ZoneInfo(value)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise UserInputError(f"Invalid SPORTS_ML_TIMEZONE/--timezone: {value}") from exc


def email_settings_from_env(
    environ: Mapping[str, str] | None = None,
) -> EmailSettings:
    """Read and validate SMTP settings before any prediction or network work."""
    env = os.environ if environ is None else environ
    host = env.get("SPORTS_ML_SMTP_HOST", "").strip()
    user = env.get("SPORTS_ML_SMTP_USER", "").strip()
    password = env.get("SPORTS_ML_SMTP_PASSWORD", "")
    from_address = env.get("SPORTS_ML_EMAIL_FROM", "").strip()
    to_raw = env.get("SPORTS_ML_EMAIL_TO", "")
    if not host:
        raise UserInputError("Missing required SPORTS_ML_SMTP_HOST.")
    if not user:
        raise UserInputError("Missing required SPORTS_ML_SMTP_USER.")
    if not password:
        raise UserInputError("Missing required SPORTS_ML_SMTP_PASSWORD.")
    if not from_address or "@" not in from_address:
        raise UserInputError("Missing or invalid SPORTS_ML_EMAIL_FROM.")
    recipients = tuple(address.strip() for address in to_raw.split(",") if address.strip())
    if not recipients or any("@" not in address for address in recipients):
        raise UserInputError("Missing or invalid SPORTS_ML_EMAIL_TO.")

    port_raw = env.get("SPORTS_ML_SMTP_PORT", "").strip()
    if not port_raw:
        raise UserInputError("Missing required SPORTS_ML_SMTP_PORT.")
    try:
        port = int(port_raw)
    except ValueError as exc:
        raise UserInputError("SPORTS_ML_SMTP_PORT must be an integer.") from exc
    if port not in (465, 587):
        raise UserInputError("SPORTS_ML_SMTP_PORT must be 465 (SSL) or 587 (STARTTLS).")
    return EmailSettings(host, port, user, password, from_address, recipients)


def _probability(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def _predicted_label(
    away_team: str,
    home_team: str,
    away: float,
    home: float,
    draw: float | None,
) -> str:
    options: list[tuple[float, str]] = [(away, away_team), (home, home_team)]
    if draw is not None:
        options.append((draw, "Draw"))
    return max(options, key=lambda item: item[0])[1]


def email_rows(result: WatchlistTodayResult, tz: tzinfo | None) -> list[EmailRow]:
    """Build the email table from the same watchlist result as the console renderer."""
    rows: list[EmailRow] = []
    for game in result.games:
        event = game.event
        kickoff = game.kickoff_utc
        date_text, time_text = format_game_start(kickoff)
        matchup = f"{event.away_team} @ {event.home_team}"
        if event.event_seq > 1:
            matchup += f" (G{event.event_seq})"
        away: float | None = None
        home: float | None = None
        draw: float | None = None
        prediction = "—"
        note = ""

        if game.prediction is not None:
            pred = game.prediction
            away = float(pred.away_win_prob)
            home = float(pred.home_win_prob)
            draw = float(getattr(pred, "draw_prob", None) or 0.0) or None
            prediction = _predicted_label(event.away_team, event.home_team, away, home, draw)
        elif game.saved is not None and game.saved.row is not None:
            row = game.saved.row
            if row.get("away_win_prob") is not None and row.get("home_win_prob") is not None:
                away = float(row["away_win_prob"])
                home = float(row["home_win_prob"])
                draw_value = row.get("draw_prob")
                draw = float(draw_value) if draw_value not in (None, 0) else None
                prediction = (
                    _predicted_label(event.away_team, event.home_team, away, home, draw)
                    + " (saved)"
                )
            stamp = row.get("predicted_at_utc")
            if stamp is not None:
                stamp_dt = stamp.astimezone(tz) if isinstance(stamp, datetime) else None
                stamp_text = stamp_dt.strftime("%Y-%m-%d %H:%M %Z") if stamp_dt else "?"
                note = f"saved pregame prediction from {stamp_text} (historical)"
            else:
                note = "saved pregame prediction (historical)"
        if not note:
            if game.status is not EventStatus.UPCOMING:
                reason = game.saved.reason if game.saved is not None else "no saved prediction"
                note = f"{game.status.value.lower()}; no verified pregame prediction ({reason})"
            elif game.note:
                note = game.note
        elif game.status is not EventStatus.UPCOMING:
            note = f"{game.status.value} — {note}"
        rows.append(
            EmailRow(
                date_text,
                time_text,
                event.sport,
                event.league.upper(),
                matchup,
                prediction,
                away,
                home,
                draw,
                game.status.value,
                note,
            )
        )
    return rows


def _warnings(result: WatchlistTodayResult) -> list[str]:
    warnings = list(result.warnings)
    for issue in result.issues:
        text = f"{issue.sport}/{issue.league} {issue.subject}: {issue.reason.value}"
        if issue.detail:
            text += f" — {issue.detail}"
        if text not in warnings:
            warnings.append(text)
    return warnings


def _row_cells(row: EmailRow, has_draw: bool) -> list[str]:
    values = [
        f"{row.date} {row.time}",
        row.sport,
        row.league,
        row.matchup,
        row.prediction,
        _probability(row.away),
    ]
    if has_draw:
        values.append(_probability(row.draw))
    values.append(_probability(row.home))
    return values


def _html_table(rows: list[EmailRow], headers: list[str], has_draw: bool) -> str:
    heading = "".join(
        '<th scope="col" style="padding:12px 10px;text-align:'
        + ("right" if header.startswith("P(") else "left")
        + ';border-bottom:2px solid #cbd5e1;color:#334155;font-size:12px;">'
        + html.escape(header)
        + "</th>"
        for header in headers
    )
    body: list[str] = []
    for index, row in enumerate(rows):
        cells: list[str] = []
        for column, value in enumerate(_row_cells(row, has_draw)):
            style = "padding:12px 10px;border-bottom:1px solid #e2e8f0;vertical-align:top;"
            if column == 0:
                style += "white-space:nowrap;"
            if column >= 5:
                style += "text-align:right;white-space:nowrap;"
            if column in (3, 4):
                style += "font-weight:600;"
            cells.append(f'<td style="{style}">{html.escape(value)}</td>')
        color = "#ffffff" if index % 2 == 0 else "#f8fafc"
        body.append(f'<tr style="background-color:{color};">' + "".join(cells) + "</tr>")
    return (
        '<table id="games" width="100%" cellpadding="0" cellspacing="0" '
        'style="width:100%;border-collapse:collapse;font-size:13px;line-height:1.5;">'
        '<thead><tr style="background-color:#f1f5f9;">'
        + heading
        + "</tr></thead><tbody>"
        + "".join(body)
        + "</tbody></table>"
    )


def _html_report(
    local_day: date, rows: list[EmailRow], headers: list[str], warnings: list[str], has_draw: bool
) -> str:
    if rows:
        content = (
            '<div style="width:100%;overflow-x:auto;">'
            + _html_table(rows, headers, has_draw)
            + "</div>"
        )
        notes: list[str] = []
        for row in rows:
            if row.note:
                note = row.note
                if not note.startswith(f"{row.status} — "):
                    note = f"{row.status} — {note}"
                notes.append(
                    f"<li><strong>{html.escape(row.matchup)}</strong>: {html.escape(note)}</li>"
                )
        if notes:
            content += (
                '<h2 style="margin:24px 0 8px;font-size:16px;color:#334155;">Game notes</h2>'
                '<ul style="margin:0;padding-left:20px;color:#475569;'
                'font-size:13px;line-height:1.7;">' + "".join(notes) + "</ul>"
            )
    else:
        content = (
            '<p style="margin:0;padding:24px;background-color:#f8fafc;'
            'color:#475569;line-height:1.6;">No watchlist games today '
            f"({local_day.isoformat()}, local time).</p>"
        )
    if warnings:
        content += (
            '<div style="margin-top:24px;padding:16px;background-color:#fffbeb;'
            'border-left:4px solid #d97706;color:#92400e;">'
            '<h2 style="margin:0 0 8px;font-size:16px;">Warnings</h2>'
            '<ul style="margin:0;padding-left:20px;font-size:13px;line-height:1.7;">'
            + "".join(f"<li>{html.escape(warning)}</li>" for warning in warnings)
            + "</ul></div>"
        )
    day_label = local_day.strftime("%A, %B %d, %Y")
    count_label = f"{len(rows)} watchlist {'game' if len(rows) == 1 else 'games'}"
    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8" />'
        '<meta name="viewport" content="width=device-width, initial-scale=1" />'
        "<title>Watchlist games</title></head>"
        '<body style="margin:0;padding:16px;background-color:#f1f5f9;'
        'font-family:Arial,Helvetica,sans-serif;color:#0f172a;">'
        '<table role="presentation" width="100%" cellpadding="0" cellspacing="0" '
        'style="width:100%;table-layout:fixed;">'
        '<tr><td align="center">'
        '<table role="presentation" width="100%" cellpadding="0" cellspacing="0" '
        'style="width:100%;max-width:900px;table-layout:fixed;background-color:#ffffff;'
        'border:1px solid #e2e8f0;border-radius:8px;">'
        '<tr><td style="padding:24px;background-color:#0f172a;color:#ffffff;">'
        '<p style="margin:0 0 8px;color:#cbd5e1;font-size:12px;letter-spacing:1px;">'
        "SPORTS ANALYTICS ML</p>"
        '<h1 style="margin:0 0 8px;font-size:26px;">Your Watchlist Games</h1>'
        f'<p style="margin:0;color:#cbd5e1;font-size:14px;">{day_label} &middot; {count_label}'
        " &middot; Game times in the sender's local timezone</p></td></tr>"
        '<tr><td style="padding:20px 16px;">' + content + "</td></tr>"
        '<tr><td style="padding:16px 24px;border-top:1px solid #e2e8f0;'
        'color:#64748b;font-size:12px;line-height:1.6;">'
        "Saved predictions are historical, not freshly generated."
        "</td></tr></table></td></tr></table></body></html>"
    )


def compose_email(
    settings: EmailSettings,
    result: WatchlistTodayResult,
    *,
    tz: tzinfo | None,
    now: datetime | None = None,
) -> EmailMessage:
    """Compose a multipart/alternative plain-text and HTML watchlist-slate report."""
    clock = now or datetime.now(tz=UTC)
    local_day = result.day
    rows = email_rows(result, tz)
    subject = f"Watchlist games for {local_day.isoformat()} ({len(rows)} games)"
    message = EmailMessage()
    message["From"] = settings.from_address
    message["To"] = ", ".join(settings.to_addresses)
    message["Subject"] = subject
    message["Date"] = format_datetime(clock)

    has_draw = any(row.draw is not None for row in rows)
    headers = [
        "Date / Time (local)",
        "Sport",
        "League",
        "Matchup",
        "Prediction",
        "P(Away)",
    ]
    if has_draw:
        headers.append("P(Draw)")
    headers.append("P(Home)")
    if not rows:
        plain = f"No watchlist games today ({local_day.isoformat()}, local time).\n"
    else:
        plain_lines = [" | ".join(headers)]
        for row in rows:
            plain_lines.append(" | ".join(_row_cells(row, has_draw)))
            if row.note:
                plain_lines.append(f"  {row.matchup}: {row.status} — {row.note}")
        plain = "\n".join(plain_lines) + "\n"

    warnings = _warnings(result)
    if warnings:
        plain += "\nWarnings:\n" + "\n".join(f"- {warning}" for warning in warnings)
    message.set_content(plain)
    message.add_alternative(
        _html_report(local_day, rows, headers, warnings, has_draw), subtype="html"
    )
    return message


def _slate_fingerprint(
    day: date,
    recipients: tuple[str, ...],
    result: WatchlistTodayResult,
    tz: tzinfo | None,
) -> str:
    payload = {
        "day": day.isoformat(),
        "recipients": sorted(recipients),
        "rows": [
            {
                "date": row.date,
                "time": row.time,
                "sport": row.sport,
                "league": row.league,
                "matchup": row.matchup,
                "prediction": row.prediction,
                "away": row.away,
                "home": row.home,
                "draw": row.draw,
                "status": row.status,
                "note": row.note,
            }
            for row in email_rows(result, tz)
        ],
        "warnings": _warnings(result),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class SMTPClient(Protocol):
    def ehlo(self) -> object: ...
    def starttls(self) -> object: ...
    def login(self, user: str, password: str) -> object: ...
    def send_message(self, message: EmailMessage) -> object: ...
    def quit(self) -> object: ...


SMTPFactory = Callable[..., SMTPClient]


def send_email_report(
    settings: EmailSettings,
    result: WatchlistTodayResult,
    predictions_dir: Path,
    *,
    tz: tzinfo | None,
    email_on_empty: bool = False,
    force: bool = False,
    smtp_factory: SMTPFactory | None = None,
    now: datetime | None = None,
) -> bool:
    """Send once per date/recipient/slate, recording a marker only after successful SMTP."""
    if not result.games and not email_on_empty:
        return False

    fingerprint = _slate_fingerprint(result.day, settings.to_addresses, result, tz)
    marker = predictions_dir / "email_sent" / f"{fingerprint}.json"
    marker_payload = json.dumps(
        {
            "date": result.day.isoformat(),
            "recipients": list(settings.to_addresses),
            "slate_fingerprint": fingerprint,
        },
        sort_keys=True,
    )
    with file_lock(marker):
        if marker.exists() and not force:
            return False
        message = compose_email(settings, result, tz=tz, now=now)
        factory = smtp_factory
        try:
            if factory is None:
                if settings.port == 465:

                    def factory(**kwargs: object) -> SMTPClient:
                        return smtplib.SMTP_SSL(
                            settings.host,
                            settings.port,
                            timeout=30,
                        )
                else:

                    def factory(**kwargs: object) -> SMTPClient:
                        return smtplib.SMTP(
                            settings.host,
                            settings.port,
                            timeout=30,
                        )

            smtp = factory(host=settings.host, port=settings.port, timeout=30)
            if settings.port == 587:
                smtp.ehlo()
                smtp.starttls()
                smtp.ehlo()
            smtp.login(settings.user, settings.password)
            smtp.send_message(message)
            smtp.quit()
        except (smtplib.SMTPException, OSError) as exc:
            raise EmailDeliveryError(f"SMTP delivery failed: {exc}") from exc
        write_text_atomic(marker, marker_payload)
    return True
