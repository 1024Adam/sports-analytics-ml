"""`sports-ml ingest` (thin: parse options -> `get_plugin(sport).ingest`)."""

from __future__ import annotations

from typing import Annotated

import typer

from sports_ml.cli import context
from sports_ml.config import get_settings
from sports_ml.sports.plugin import IngestRequest
from sports_ml.sports.registry import get_plugin


def ingest_command(
    sport: Annotated[
        str,
        typer.Option(
            "--sport", help="Sport plugin slug ('hockey', 'soccer', 'baseball', or 'football')."
        ),
    ] = "hockey",
    league: Annotated[
        str,
        typer.Option(
            "--league", help="League filter (baseball: 'mlb'|'npb'|'all'; football: 'nfl')."
        ),
    ] = "all",
    seasons: Annotated[
        str | None,
        typer.Option(
            "--seasons",
            help="Comma-separated season IDs or ranges (e.g., 20232024,20242025 or 2023-2026).",
        ),
    ] = None,
    from_year: Annotated[
        int | None,
        typer.Option(
            "--from-year",
            "--since",
            help=(
                "Ingest all seasons from this starting year (e.g., 2023 or 20232024) "
                "through the active season."
            ),
        ),
    ] = None,
    current_season: Annotated[
        bool,
        typer.Option("--current-season", help="Sync active season-to-date schedule and boxscores."),
    ] = False,
    start_date: Annotated[
        str | None,
        typer.Option("--start-date", help="Start date (YYYY-MM-DD) for incremental sync."),
    ] = None,
    end_date: Annotated[
        str | None,
        typer.Option("--end-date", help="End date (YYYY-MM-DD) for incremental sync."),
    ] = None,
    offline: Annotated[
        bool,
        typer.Option("--offline", help="Reconcile from cached raw files without network calls."),
    ] = False,
) -> None:
    """Download, cache, and reconcile raw sport feeds into Silver Parquet tables."""
    request = IngestRequest(
        league=league,
        seasons=seasons,
        from_year=from_year,
        current_season=current_season,
        start_date=start_date,
        end_date=end_date,
        offline=offline,
    )
    with context.usage_errors(ValueError):
        get_plugin(sport).ingest(get_settings(), request, context.console)
