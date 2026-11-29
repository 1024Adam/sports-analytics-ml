"""`sports-ml predict` (including the cross-sport `--starred` mode)."""

from __future__ import annotations

from typing import Annotated

import typer

from sports_ml.cli import context
from sports_ml.cli.starred import run_starred_predict
from sports_ml.config import get_settings
from sports_ml.core.errors import UserInputError
from sports_ml.core.seasons import parse_iso_date
from sports_ml.sports.plugin import PredictRequest
from sports_ml.sports.registry import get_plugin


def _validate_starred_options(
    *,
    today: bool,
    n_games: int | None,
    conflicts: list[str],
) -> None:
    if today and n_games is not None:
        raise typer.BadParameter(
            "--games cannot be combined with --today: --today lists every starred game "
            "today (including both games of a doubleheader) and never truncates."
        )
    if conflicts:
        raise typer.BadParameter(
            f"--starred cannot be combined with {', '.join(conflicts)}; "
            "it predicts every starred team's next game across all sports."
        )


def predict_command(
    target: Annotated[
        str | None,
        typer.Argument(help="Optional: 'starred' (alias of --starred)."),
    ] = None,
    sport: Annotated[
        str | None,
        typer.Option(
            "--sport",
            help="Sport slug: 'hockey' (default), 'soccer', 'baseball', or 'football'.",
        ),
    ] = None,
    league: Annotated[
        str,
        typer.Option("--league", help="Baseball league filter ('mlb', 'npb', or 'all')."),
    ] = "all",
    game_date: Annotated[
        str | None,
        typer.Option("--date", help="Target prediction date (YYYY-MM-DD)."),
    ] = None,
    matchup: Annotated[
        str | None,
        typer.Option(
            "--matchup", help="Optional matchup filter (e.g., TOR@BOS, MCI@ARS, SDP@LAD, YOM@HAN)."
        ),
    ] = None,
    game_seq: Annotated[
        int | None,
        typer.Option("--game-seq", help="Doubleheader game sequence (1 or 2)."),
    ] = None,
    team: Annotated[
        str | None,
        typer.Option(
            "--team",
            "-t",
            help="Predict the next scheduled game(s) for a specific team (e.g., COL, LAD, HAN).",
        ),
    ] = None,
    n_games: Annotated[
        int | None,
        typer.Option(
            "--games",
            "-n",
            min=1,
            help="Number of upcoming games to predict for --team (defaults to 1).",
        ),
    ] = None,
    include_players: Annotated[
        bool,
        typer.Option(
            "--include-players/--no-include-players",
            help="Run Stage 2 player stat projections.",
        ),
    ] = False,
    verbose: Annotated[
        bool,
        typer.Option("--verbose", help="Show additional sport-specific prediction columns."),
    ] = False,
    show_warnings: Annotated[
        bool,
        typer.Option("--show-warnings", help="Print prediction and sync warnings."),
    ] = False,
    offline: Annotated[
        bool,
        typer.Option("--offline", help="Skip live network sync and use cached Silver tables."),
    ] = False,
    season: Annotated[
        int | None,
        typer.Option("--season", help="Football season year (defaults to the upcoming slate)."),
    ] = None,
    week: Annotated[
        int | None,
        typer.Option("--week", min=1, help="Football week (defaults to the upcoming slate)."),
    ] = None,
    starred: Annotated[
        bool,
        typer.Option(
            "--starred",
            help="Predict the next game(s) of every starred team across sports "
            "(see `sports-ml starred`). Exclusive with --sport/--team/--matchup/--date.",
        ),
    ] = False,
    today: Annotated[
        bool,
        typer.Option(
            "--today",
            help="With --starred: show ALL of today's (local calendar day) starred games, "
            "including started/finished ones (status plus the latest verified saved pregame "
            "prediction; never a new prediction for a started game). Incompatible with --games.",
        ),
    ] = False,
    debug: Annotated[
        bool,
        typer.Option(
            "--debug",
            "-d",
            help="Show progress and timing output (sync, feature rebuild, per-team steps).",
        ),
    ] = False,
) -> None:
    """Generate Stage 1 game win probabilities and optional Stage 2 player projections."""
    if target is not None and target.strip().lower() != "starred":
        raise typer.BadParameter(f"Unknown predict target '{target}'. Did you mean 'starred'?")
    if today and not (starred or target is not None):
        raise typer.BadParameter("--today is only valid with --starred (or `predict starred`).")
    if starred or target is not None:
        conflicts = [
            flag
            for flag, value in (
                ("--sport", sport),
                ("--team", team),
                ("--matchup", matchup),
                ("--date", game_date),
            )
            if value is not None
        ]
        _validate_starred_options(today=today, n_games=n_games, conflicts=conflicts)
        run_starred_predict(
            n_games=n_games if n_games is not None else 1,
            include_players=include_players,
            offline=offline,
            verbose=verbose,
            show_warnings=show_warnings,
            debug=debug,
            today=today,
        )
        return

    if team and matchup:
        raise typer.BadParameter("Specify either --team or --matchup, not both.")
    if n_games is not None and not team:
        raise typer.BadParameter("--games requires --team to be specified.")
    with context.usage_errors(UserInputError):
        plugin = get_plugin(sport or "hockey")
        request = PredictRequest(
            league=plugin.normalize_league(league),
            game_date=parse_iso_date(game_date, "--date"),
            matchup=matchup,
            game_seq=game_seq,
            team=team,
            n_games=n_games,
            include_players=include_players,
            verbose=verbose,
            show_warnings=show_warnings,
            offline=offline,
            season=season,
            week=week,
            debug=debug,
        )
        plugin.predict(get_settings(), request, context.console)
