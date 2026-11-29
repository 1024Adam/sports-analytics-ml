"""`sports-ml starred ...` commands and the `predict --starred` runner."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.table import Table

from sports_ml.config import get_settings
from sports_ml.core.starred import (
    StarredConfigError,
    StarredTeamsConfig,
    resolve_team,
    starred_teams_path,
)

starred_app = typer.Typer(
    name="starred",
    help="Manage your starred teams (used by `sports-ml predict --starred`).",
    no_args_is_help=True,
)


def _load_starred() -> tuple[Path, StarredTeamsConfig]:
    from sports_ml.sports.starred import register_default_team_resolvers

    register_default_team_resolvers()
    path = starred_teams_path()
    try:
        return path, StarredTeamsConfig.load(path)
    except StarredConfigError as exc:
        raise typer.BadParameter(str(exc)) from exc


@starred_app.command("add")
def starred_add_command(
    sport: Annotated[
        str, typer.Option("--sport", help="'hockey', 'soccer', 'baseball', or 'football'.")
    ],
    team: Annotated[str, typer.Option("--team", "-t", help="Team code or name (e.g. COL, ARS).")],
    league: Annotated[
        str | None,
        typer.Option("--league", help="'nhl', 'epl', 'mlb'/'npb', or 'nfl' (auto-resolved)."),
    ] = None,
    label: Annotated[str | None, typer.Option("--label", help="Optional display label.")] = None,
) -> None:
    """Star a team (keyed by sport, league and team)."""
    from sports_ml import cli

    path, config = _load_starred()
    try:
        updated, entry, added = config.add(sport, team, league, label)
        full_name = resolve_team(entry.sport, entry.team, entry.league).full_name
        if added:
            updated.save(path)
    except StarredConfigError as exc:
        raise typer.BadParameter(str(exc)) from exc
    verb = "Starred" if added else "Already starred"
    cli.console.print(f"{verb}: {entry.sport} / {entry.league} / {entry.team} ({full_name})")


@starred_app.command("remove")
def starred_remove_command(
    sport: Annotated[str, typer.Option("--sport", help="Sport slug.")],
    team: Annotated[str, typer.Option("--team", "-t", help="Team code or name.")],
    league: Annotated[str | None, typer.Option("--league", help="League filter.")] = None,
) -> None:
    """Remove a starred team."""
    from sports_ml import cli

    path, config = _load_starred()
    try:
        updated, removed = config.remove(sport, team, league)
    except StarredConfigError as exc:
        raise typer.BadParameter(str(exc)) from exc
    if not removed:
        cli.console.print(f"[yellow]Not starred:[/yellow] {sport} {team}")
        raise typer.Exit(code=1)
    updated.save(path)
    for entry in removed:
        cli.console.print(f"Removed: {entry.sport} / {entry.league} / {entry.team}")


@starred_app.command("list")
def starred_list_command() -> None:
    """List starred teams."""
    from sports_ml import cli
    from sports_ml.cli.starred_adapters import EMPTY_HINT

    path, config = _load_starred()
    if not config.teams:
        cli.console.print(EMPTY_HINT)
        return
    table = Table(title=f"Starred Teams ({path})")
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
    cli.console.print(table)


def run_starred_predict(
    *,
    n_games: int,
    include_players: bool,
    offline: bool,
    verbose: bool = False,
    show_warnings: bool = False,
    debug: bool = False,
    today: bool = False,
) -> None:
    # Resolved through the `cli` module at call time so per-sport helpers stay patchable there.
    from sports_ml import cli
    from sports_ml.cli.starred_adapters import run_starred_command, run_starred_today_command

    console = cli.console
    settings = get_settings()
    _path, config = _load_starred()

    def sync_hockey() -> None:
        cli._run_hockey_ingestion(settings, current_season=True, offline=False, team=None)

    def sync_soccer() -> None:
        cli._run_soccer_ingestion(settings, current_season=True, offline=False)

    def sync_baseball() -> None:
        cli._run_baseball_ingestion(settings, league="all", current_season=True, offline=False)

    def sync_football() -> None:
        cli._run_football_ingestion(
            settings,
            from_year=None,
            current_season=True,
            start_date=None,
            end_date=None,
            verbose=debug,
        )

    sync: dict[str, Callable[[], None]] = {
        "hockey": sync_hockey,
        "soccer": sync_soccer,
        "baseball": sync_baseball,
        "football": sync_football,
    }
    from sports_ml.sports.football.reporting import render_football_predictions

    renderers: dict[str, Callable[[list[Any]], None]] = {
        "hockey": lambda preds: cli._render_predictions(
            preds, verbose=verbose, show_warnings=show_warnings, show_table=False
        ),
        "soccer": lambda preds: cli._render_soccer_predictions(
            preds, verbose=verbose, show_warnings=show_warnings, show_table=False
        ),
        "baseball": lambda preds: cli._render_baseball_predictions(
            preds, verbose=verbose, show_warnings=show_warnings, show_table=False
        ),
        "football": lambda preds: render_football_predictions(
            console, preds, verbose=verbose, show_warnings=show_warnings, show_table=False
        ),
    }
    if today:
        code = run_starred_today_command(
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
        )
    else:
        code = run_starred_command(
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
        )
    if code != 0:
        raise typer.Exit(code=code)
