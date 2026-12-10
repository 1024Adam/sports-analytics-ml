"""`sports-ml score-predictions`."""

from __future__ import annotations

from typing import Annotated

import typer

from sports_ml.cli import context
from sports_ml.config import get_settings
from sports_ml.core.errors import UserInputError
from sports_ml.core.watchlist.watchlist import WatchlistConfigError
from sports_ml.sports.registry import get_plugin


def score_predictions_command(
    sport: Annotated[
        str,
        typer.Option(
            "--sport",
            "-s",
            help="Sport plugin slug ('hockey', 'soccer', 'baseball', or 'football').",
        ),
    ] = "hockey",
    team: Annotated[
        str | None,
        typer.Option("--team", "-t", help="Filter by an existing team code or name."),
    ] = None,
    last_games: Annotated[
        int | None,
        typer.Option("--last-games", "-n", help="Use the most recent N eligible games."),
    ] = None,
) -> None:
    """Score the live append-only prediction ledger against completed Silver games."""
    with context.usage_errors():
        if last_games is not None and last_games <= 0:
            raise UserInputError("--last-games must be a positive integer.")
        if last_games is not None and team is None:
            raise UserInputError("--team is required when --last-games is supplied.")

        plugin = get_plugin(sport)
        normalized_team: str | None = None
        if team is not None:
            try:
                normalized_team = plugin.team_resolver.resolve(team, None).team
            except WatchlistConfigError as exc:
                raise UserInputError(str(exc)) from exc

        if normalized_team is None and last_games is None:
            plugin.score(get_settings(), context.console)
        else:
            plugin.score(
                get_settings(),
                context.console,
                team=normalized_team,
                last_games=last_games,
            )
