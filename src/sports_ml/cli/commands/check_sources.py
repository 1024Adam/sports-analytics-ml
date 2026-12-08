"""`sports-ml check-sources`."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated

import typer
from rich.table import Table

from sports_ml.cli import context
from sports_ml.config import get_settings
from sports_ml.core.data.health import DataSourceHealthResult
from sports_ml.sports.registry import get_plugin


def render_source_health(slug: str, results: Sequence[DataSourceHealthResult]) -> None:
    """Print the per-source health table; exit nonzero if any source failed."""
    table = Table(title=f"Upstream Data Source Health ({slug.upper()})")
    table.add_column("Source", style="cyan", no_wrap=True)
    table.add_column("Status", justify="center")
    table.add_column("Latency", justify="right")
    table.add_column("Details")

    all_healthy = True
    for res in results:
        status_str = "[bold green]PASS[/bold green]" if res.healthy else "[bold red]FAIL[/bold red]"
        if not res.healthy:
            all_healthy = False
        table.add_row(
            res.source,
            status_str,
            f"{res.latency_ms:.0f} ms",
            res.details,
        )

    context.console.print(table)
    if not all_healthy:
        raise typer.Exit(code=1)


def check_sources_command(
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
        typer.Option(
            "--league", help="League filter (baseball: 'mlb'|'npb'|'all'; football: 'nfl')."
        ),
    ] = "all",
    team: Annotated[
        str,
        typer.Option("--team", help="Sample NHL team tricode for roster and MoneyPuck probes."),
    ] = "BOS",
) -> None:
    """Verify live connectivity and schema contracts across all external data feeds."""
    with context.usage_errors():
        plugin = get_plugin(sport)
        results = plugin.check_sources(
            get_settings(), league=plugin.normalize_league(league), team=team
        )
    render_source_health(plugin.slug, results)
