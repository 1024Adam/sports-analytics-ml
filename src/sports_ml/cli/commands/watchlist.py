"""`sports-ml watchlist ...` commands and the `predict --watchlist` runner."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.table import Table

from sports_ml.config import get_settings
from sports_ml.core.data.concurrency import ConcurrencyLimits, make_budget
from sports_ml.core.watchlist.email import EmailSettings
from sports_ml.core.watchlist.watchlist import (
    WatchlistConfig,
    WatchlistConfigError,
    resolve_team,
    watchlist_path,
)

watchlist_app = typer.Typer(
    name="watchlist",
    help="Manage your watchlist teams (used by `sports-ml predict --watchlist`).",
    no_args_is_help=True,
    context_settings={"help_option_names": ["-h", "--help"]},
)


def _load_watchlist() -> tuple[Path, WatchlistConfig]:
    from sports_ml.sports.watchlist import register_default_team_resolvers

    register_default_team_resolvers()
    path = watchlist_path()
    try:
        return path, WatchlistConfig.load(path)
    except WatchlistConfigError as exc:
        raise typer.BadParameter(str(exc)) from exc


@watchlist_app.command("add")
def watchlist_add_command(
    sport: Annotated[
        str,
        typer.Option("--sport", "-s", help="'hockey', 'soccer', 'baseball', or 'football'."),
    ],
    team: Annotated[str, typer.Option("--team", "-t", help="Team code or name (e.g. COL, ARS).")],
    league: Annotated[
        str | None,
        typer.Option("--league", help="'nhl', 'epl', 'mlb'/'npb', or 'nfl' (auto-resolved)."),
    ] = None,
    label: Annotated[str | None, typer.Option("--label", help="Optional display label.")] = None,
) -> None:
    """Add a team to your watchlist (keyed by sport, league and team)."""
    from sports_ml.cli import context

    path, config = _load_watchlist()
    try:
        updated, entry, added = config.add(sport, team, league, label)
        full_name = resolve_team(entry.sport, entry.team, entry.league).full_name
        if added:
            updated.save(path)
    except WatchlistConfigError as exc:
        raise typer.BadParameter(str(exc)) from exc
    verb = "Added to watchlist" if added else "Already on watchlist"
    context.console.print(f"{verb}: {entry.sport} / {entry.league} / {entry.team} ({full_name})")


@watchlist_app.command("remove")
def watchlist_remove_command(
    sport: Annotated[
        str,
        typer.Option("--sport", "-s", help="Sport slug."),
    ],
    team: Annotated[str, typer.Option("--team", "-t", help="Team code or name.")],
    league: Annotated[str | None, typer.Option("--league", help="League filter.")] = None,
) -> None:
    """Remove a team from your watchlist."""
    from sports_ml.cli import context

    path, config = _load_watchlist()
    try:
        updated, removed = config.remove(sport, team, league)
    except WatchlistConfigError as exc:
        raise typer.BadParameter(str(exc)) from exc
    if not removed:
        context.console.print(f"[yellow]Not on watchlist:[/yellow] {sport} {team}")
        raise typer.Exit(code=1)
    updated.save(path)
    for entry in removed:
        context.console.print(f"Removed: {entry.sport} / {entry.league} / {entry.team}")


@watchlist_app.command("list")
def watchlist_list_command() -> None:
    """List watchlist teams."""
    from sports_ml.cli import context
    from sports_ml.cli.render.watchlist import EMPTY_HINT

    path, config = _load_watchlist()
    if not config.teams:
        context.console.print(EMPTY_HINT)
        return
    table = Table(title=f"Watchlist Teams ({path})")
    for col in ("Sport", "League", "Team", "Name", "Label"):
        table.add_column(col)
    for t in config.teams:
        table.add_row(
            t.sport,
            t.league,
            t.team,
            resolve_team(t.sport, t.team, t.league).full_name,
            t.label or "",
        )
    context.console.print(table)


def run_watchlist_predict(
    *,
    n_games: int,
    include_players: bool,
    offline: bool,
    verbose: bool = False,
    show_warnings: bool = False,
    debug: bool = False,
    today: bool = False,
    concurrency: ConcurrencyLimits | None = None,
    email: bool = False,
    email_on_empty: bool = False,
    force_email: bool = False,
    timezone: str | None = None,
    email_settings: EmailSettings | None = None,
) -> None:
    from sports_ml.cli import context
    from sports_ml.cli.render.watchlist import run_watchlist_command, run_watchlist_today_command
    from sports_ml.sports.registry import available_sports, get_plugin

    console = context.console
    settings = get_settings()
    _path, config = _load_watchlist()
    budget = make_budget(concurrency or ConcurrencyLimits())

    plugins = [get_plugin(slug) for slug in available_sports()]
    sync: dict[str, Callable[[], None]] = {
        plugin.slug: partial(plugin.sync_current_season, settings, console, debug=debug)
        for plugin in plugins
    }
    renderers: dict[str, Callable[[list[Any]], None]] = {
        plugin.slug: partial(
            plugin.render_predictions,
            console,
            verbose=verbose,
            show_warnings=show_warnings,
            show_table=False,
        )
        for plugin in plugins
    }
    if today:
        code = run_watchlist_today_command(
            console,
            settings,
            config,
            include_players=include_players,
            offline=offline,
            sync=sync,
            renderers=renderers,
            show_warnings=show_warnings,
            debug=debug,
            verbose=verbose,
            budget=budget,
            email=email,
            email_on_empty=email_on_empty,
            force_email=force_email,
            timezone=timezone,
            email_settings=email_settings,
        )
    else:
        code = run_watchlist_command(
            console,
            settings,
            config,
            n_games=n_games,
            include_players=include_players,
            offline=offline,
            sync=sync,
            renderers=renderers,
            show_warnings=show_warnings,
            debug=debug,
            verbose=verbose,
            budget=budget,
        )
    if code != 0:
        raise typer.Exit(code=code)
