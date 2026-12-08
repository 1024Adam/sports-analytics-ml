"""`sports-ml train`."""

from __future__ import annotations

from typing import Annotated

import typer

from sports_ml.cli import context
from sports_ml.config import get_settings
from sports_ml.core.errors import UserInputError
from sports_ml.orchestration.refresh import InsufficientTrainingDataError
from sports_ml.sports.registry import get_plugin


def train_command(
    sport: Annotated[
        str,
        typer.Option(
            "--sport",
            "-s",
            help="Sport plugin slug ('hockey', 'soccer', 'baseball', or 'football').",
        ),
    ] = "hockey",
    league: Annotated[
        str,
        typer.Option("--league", help="Baseball league filter ('mlb', 'npb', or 'all')."),
    ] = "all",
    include_stage2: Annotated[
        bool,
        typer.Option(
            "--include-stage2/--no-include-stage2",
            help="Also train Stage 2 player stat projection models.",
        ),
    ] = False,
    version: Annotated[
        str,
        typer.Option("--version", help="Model artifact version tag."),
    ] = "v1",
) -> None:
    """Build/refresh Gold features and fit production model artifacts."""
    with context.usage_errors(UserInputError, InsufficientTrainingDataError):
        plugin = get_plugin(sport)
        summary = plugin.train(
            get_settings(),
            version=version,
            include_stage2=include_stage2,
            league=plugin.normalize_league(league),
            console=context.console,
        )
    context.console.print(summary.message)
