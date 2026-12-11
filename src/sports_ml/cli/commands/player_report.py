"""`sports-ml player-report`."""

from __future__ import annotations

from typing import Annotated

import typer

from sports_ml.cli import context
from sports_ml.config import get_settings
from sports_ml.core.errors import UserInputError
from sports_ml.core.watchlist.watchlist import WatchlistConfigError
from sports_ml.sports.plugin import PlayerReportRequest
from sports_ml.sports.registry import get_plugin


def player_report_command(
    sport: Annotated[
        str,
        typer.Option("--sport", "-s", help="Sport plugin slug."),
    ],
    position: Annotated[
        str,
        typer.Option("--position", "-p", help="Sport-specific position label."),
    ],
    team: Annotated[
        str | None,
        typer.Option("--team", "-t", help="Optional team code or name."),
    ] = None,
) -> None:
    """Rank players by saved pregame model counterfactual impact."""
    with context.usage_errors(UserInputError):
        plugin = get_plugin(sport)
        normalized_position = position.strip().upper()
        if normalized_position not in plugin.player_positions:
            valid = ", ".join(plugin.player_positions)
            raise UserInputError(
                f"Unsupported position '{position}' for sport '{plugin.slug}'. "
                f"Valid positions: {valid or '(none)'}."
            )
        if not plugin.supports_player_report:
            raise UserInputError(
                f"Sport '{plugin.slug}' does not provide pregame player-impact snapshots."
            )

        normalized_team: str | None = None
        if team is not None:
            try:
                normalized_team = plugin.team_resolver.resolve(team, None).team
            except WatchlistConfigError as exc:
                raise UserInputError(str(exc)) from exc

        plugin.player_report(
            get_settings(),
            PlayerReportRequest(position=normalized_position, team=normalized_team),
            context.console,
        )
