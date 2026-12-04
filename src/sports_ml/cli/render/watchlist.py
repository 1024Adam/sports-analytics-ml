"""Rendering and run commands for the watchlist (used by `sports_ml.cli.commands.watchlist`).

The per-sport adapters live with each sport plugin (`sports/<sport>/watchlist.py`, composed by
`sports_ml.sports.watchlist.build_watchlist_adapters`); this module only runs them and prints
results. Watchlist predictions are identical to the single-team command because each adapter calls
the exact plugin entry point behind `predict --sport X --team Y --games N`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import polars as pl
import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from sports_ml.config import Settings
from sports_ml.core.data.concurrency import ExecutionBudget
from sports_ml.core.formatting import format_game_start, format_outcome_probabilities
from sports_ml.core.watchlist.email import (
    EmailDeliveryError,
    EmailSettings,
    send_email_report,
    validate_timezone,
)
from sports_ml.core.watchlist.watchlist import (
    WatchlistConfig,
    WatchlistRunResult,
    run_watchlist_predictions,
)
from sports_ml.core.watchlist.watchlist_today import (
    EventStatus,
    WatchedGame,
    WatchlistTodayResult,
    local_day_bounds,
    run_watchlist_today,
)
from sports_ml.sports.watchlist import build_watchlist_adapters

SyncHooks = Mapping[str, Callable[[], None]]
Renderers = Mapping[str, Callable[[list[Any]], None]]

EMPTY_HINT = (
    "No watched teams yet. Add one with `sports-ml watchlist add --sport hockey --team COL` "
    "(sports: hockey, soccer, baseball, football)."
)


def utc_now() -> datetime:
    """Wall clock for `--today`; tests replace this to freeze time."""
    return datetime.now(tz=UTC)


@dataclass(frozen=True)
class _Row:
    """One line of the unified watchlist table (any sport, generated or saved)."""

    when: datetime | None
    sport: str
    league: str
    matchup: str
    predicted: str
    away: float | None
    home: float | None
    draw: float | None = None
    detail: str = ""


def _predicted_label(
    away: str, home: str, p_away: float, p_draw: float | None, p_home: float
) -> str:
    options = [(p_away, away), (p_draw or 0.0, "Draw") if p_draw else None, (p_home, home)]
    return max((o for o in options if o is not None), key=lambda o: o[0])[1]


def _expected_score(pred: Any) -> str:
    """Compact expected score for `--verbose` (each sport names the attributes differently)."""
    for away_attr, home_attr in (
        ("expected_away_goals", "expected_home_goals"),
        ("expected_away_runs", "expected_home_runs"),
        ("expected_away_score", "expected_home_score"),
    ):
        if hasattr(pred, away_attr):
            return f"{getattr(pred, away_attr):.2f} - {getattr(pred, home_attr):.2f}"
    return ""


def _matchup(away: str, home: str, event_seq: int) -> str:
    return f"{away} @ {home}" + (f" (G{event_seq})" if event_seq > 1 else "")


def _row_from_prediction(
    pred: Any, sport: str, league: str, when: datetime | None, *, saved: bool = False
) -> _Row:
    draw = getattr(pred, "draw_prob", None) or None
    label = _predicted_label(
        pred.away_team, pred.home_team, pred.away_win_prob, draw, pred.home_win_prob
    )
    return _Row(
        when,
        sport,
        league,
        _matchup(pred.away_team, pred.home_team, getattr(pred, "event_seq", 1) or 1),
        label + (" (saved)" if saved else ""),
        pred.away_win_prob,
        pred.home_win_prob,
        draw,
        _expected_score(pred),
    )


def _row_from_ledger(game: WatchedGame) -> _Row | None:
    row = game.saved.row if game.saved is not None else None
    event = game.event
    base = (
        game.kickoff_utc,
        event.sport,
        event.league,
        _matchup(event.away_team, event.home_team, event.event_seq),
    )
    if row is None or row.get("home_win_prob") is None or row.get("away_win_prob") is None:
        return _Row(*base, "—", None, None)
    away, home = float(row["away_win_prob"]), float(row["home_win_prob"])
    draw = float(row["draw_prob"]) if row.get("draw_prob") else None
    return _Row(
        *base,
        _predicted_label(event.away_team, event.home_team, away, draw, home) + " (saved)",
        away,
        home,
        draw,
    )


def render_watchlist_table(
    console: Console, rows: list[_Row], *, title: str, verbose: bool = False
) -> None:
    """Single chronological table: date, sport, league, matchup, prediction and probabilities."""
    has_draw = any(r.draw for r in rows)
    table = Table(title=title)
    table.add_column("Date (local)", style="white", no_wrap=True)
    table.add_column("Time (local)", no_wrap=True)
    table.add_column("Sport", no_wrap=True)
    table.add_column("League", no_wrap=True)
    table.add_column("Matchup", style="cyan", no_wrap=True)
    table.add_column("Prediction", justify="center", min_width=10)
    table.add_column("P(Away)", justify="right", min_width=7)
    if has_draw:
        table.add_column("P(Draw)", justify="right", min_width=7)
    table.add_column("P(Home)", justify="right", min_width=7)
    if verbose:
        table.add_column("Expected score (A-H)", justify="right")
    for r in rows:
        if r.away is None or r.home is None:
            cells = ["—"] * (3 if has_draw else 2)
        else:
            probs = [r.away, *([r.draw or 0.0] if has_draw else []), r.home]
            cells = list(format_outcome_probabilities(probs))
            if has_draw and not r.draw:
                cells[1] = "—"
        values = [
            *format_game_start(r.when),
            r.sport,
            r.league.upper(),
            r.matchup,
            r.predicted,
            *cells,
        ]
        if verbose:
            values.append(r.detail)
        table.add_row(*values)
    console.print(table)


def render_watchlist_overview(
    console: Console,
    result: WatchlistRunResult,
    *,
    show_warnings: bool = False,
    verbose: bool = False,
) -> None:
    """One chronological table of upcoming watched games (kickoff shown in local time)."""
    if show_warnings:
        for warning in result.warnings:
            console.print(f"[yellow]Warning: {warning}[/yellow]")
    if result.predictions:
        rows = [
            _row_from_prediction(p.prediction, p.entry.sport, p.entry.league, p.kickoff_utc)
            for p in result.predictions
        ]
        render_watchlist_table(
            console, rows, title="Watched Teams — Upcoming Games (local time)", verbose=verbose
        )
    for skip in result.skips:
        detail = f" — {skip.detail}" if skip.detail else ""
        console.print(
            f"[red]SKIPPED[/red] {skip.entry.sport}/{skip.entry.league} {skip.entry.team}: "
            f"[bold]{skip.reason.value}[/bold]{detail}"
        )


def run_watchlist_command(
    console: Console,
    settings: Settings,
    config: WatchlistConfig,
    *,
    n_games: int,
    include_players: bool,
    offline: bool,
    sync: SyncHooks,
    renderers: Renderers,
    show_warnings: bool = False,
    debug: bool = False,
    verbose: bool = False,
    budget: ExecutionBudget | None = None,
) -> int:
    """Run `predict --watched`; returns the process exit code (non-zero only if all failed).

    Per-step progress lines are streamed only when `debug` is set.
    """
    if not config.teams:
        console.print(EMPTY_HINT)
        return 0
    adapters = build_watchlist_adapters(
        settings, include_players=include_players, offline=offline, sync=sync
    )
    result = run_watchlist_predictions(
        config.teams,
        adapters,
        n_games=n_games,
        on_event=(lambda message: console.print(f"[dim]{message}[/dim]")) if debug else None,
        budget=budget,
    )
    render_watchlist_overview(console, result, show_warnings=show_warnings, verbose=verbose)
    # Per-sport extras only (warnings, Stage 2 players, QB cards): the table is unified above.
    for _sport, group in result.by_sport().items():
        renderers[_sport]([p.prediction for p in group])
    return 0 if result.succeeded else 1


def _render_today_game_notes(
    console: Console, result: WatchlistTodayResult, *, include_players: bool
) -> None:
    for g in result.games:
        matchup = f"{g.event.away_team} @ {g.event.home_team}"
        if g.prediction is None:
            saved = g.saved
            if saved is not None and saved.row is not None:
                stamp = saved.row.get("predicted_at_utc")
                when = stamp.astimezone().strftime("%Y-%m-%d %H:%M %Z") if stamp else "?"
                console.print(
                    f"  {matchup}: {g.status.value} — saved pregame prediction from {when} "
                    "(historical, not freshly generated)."
                )
            else:
                reason = saved.reason if saved is not None else "no saved prediction"
                console.print(
                    f"  {matchup}: {g.status.value} — no verified pregame prediction ({reason})."
                )
        if g.note:
            console.print(f"  {matchup}: {escape(g.note)}")
        if include_players and g.prediction is None and g.status is not EventStatus.UPCOMING:
            players = g.saved_players
            if players is not None and not players.is_empty():
                _render_saved_players(console, g, players)
            else:
                console.print(
                    f"  {matchup}: player projections are unavailable for a game that is "
                    "not upcoming (ledgers do not store verifiable per-player projections)."
                )


def render_today_overview(
    console: Console,
    result: WatchlistTodayResult,
    *,
    include_players: bool,
    verbose: bool = False,
) -> None:
    """Single chronological table of every watched game today, plus status notes and issues."""
    for warning in result.warnings:
        console.print(f"[yellow]Warning: {escape(warning)}[/yellow]")
    day = result.day.strftime("%a %Y-%m-%d")
    if not result.games:
        console.print(f"No watched-team games scheduled today ({day}, local time).")
    else:
        rows: list[_Row] = []
        for g in result.games:
            if g.prediction is not None:
                rows.append(
                    _row_from_prediction(g.prediction, g.event.sport, g.event.league, g.kickoff_utc)
                )
            else:
                row = _row_from_ledger(g)
                assert row is not None
                rows.append(row)
        render_watchlist_table(
            console, rows, title=f"Watched Teams — Today ({day}, local time)", verbose=verbose
        )
        _render_today_game_notes(console, result, include_players=include_players)
    for issue in result.issues:
        detail = f" — {escape(issue.detail)}" if issue.detail else ""
        console.print(
            f"[red]SKIPPED[/red] {issue.sport}/{issue.league.lower()} {issue.subject}: "
            f"[bold]{issue.reason.value}[/bold]{detail}"
        )


def _render_saved_players(console: Console, game: WatchedGame, players: pl.DataFrame) -> None:
    table = Table(
        title=f"Saved player projections — {game.event.away_team} @ {game.event.home_team} "
        "(historical)"
    )
    for col in players.columns:
        table.add_column(col, no_wrap=True)
    for row in players.iter_rows():
        table.add_row(
            *("" if v is None else f"{v:.2f}" if isinstance(v, float) else str(v) for v in row)
        )
    console.print(table)


def run_watchlist_today_command(
    console: Console,
    settings: Settings,
    config: WatchlistConfig,
    *,
    include_players: bool,
    offline: bool,
    sync: SyncHooks,
    renderers: Renderers,
    show_warnings: bool = False,
    debug: bool = False,
    verbose: bool = False,
    budget: ExecutionBudget | None = None,
    email: bool = False,
    email_on_empty: bool = True,
    force_email: bool = False,
    timezone: str | None = None,
    email_settings: EmailSettings | None = None,
) -> int:
    """Run `predict --watched --today`; returns the process exit code."""
    tz = validate_timezone(timezone)
    if not config.teams:
        console.print(EMPTY_HINT)
        if email and email_settings is not None:
            now = utc_now()
            day, start, end = local_day_bounds(now, tz)
            empty_result = WatchlistTodayResult(
                day=day,
                window_utc=(start, end),
            )
            try:
                send_email_report(
                    email_settings,
                    empty_result,
                    settings.paths.predictions_dir,
                    tz=tz,
                    email_on_empty=email_on_empty,
                    force=force_email,
                    now=now,
                )
            except EmailDeliveryError as exc:
                console.print(f"[red]Email delivery failed: {escape(str(exc))}[/red]")
                raise typer.Exit(code=1) from exc
        return 0
    adapters = build_watchlist_adapters(
        settings, include_players=include_players, offline=offline, sync=sync
    )
    result = run_watchlist_today(
        config.teams,
        adapters,
        clock=lambda: utc_now(),
        tz=tz,
        on_event=(lambda message: console.print(f"[dim]{message}[/dim]")) if debug else None,
        budget=budget,
    )
    if offline:
        result.warnings.append("offline mode: schedules come from cached data and may be stale.")
    render_today_overview(console, result, include_players=include_players, verbose=verbose)
    for sport, games in result.generated_by_sport().items():
        renderers[sport]([g.prediction for g in games])
    if email and email_settings is not None:
        try:
            send_email_report(
                email_settings,
                result,
                settings.paths.predictions_dir,
                tz=tz,
                email_on_empty=email_on_empty,
                force=force_email,
            )
        except EmailDeliveryError as exc:
            console.print(f"[red]Email delivery failed: {escape(str(exc))}[/red]")
            raise typer.Exit(code=1) from exc
    return result.exit_code


__all__ = [
    "EMPTY_HINT",
    "render_today_overview",
    "render_watchlist_overview",
    "run_watchlist_command",
    "run_watchlist_today_command",
    "utc_now",
]
