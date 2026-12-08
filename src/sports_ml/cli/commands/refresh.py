"""`sports-ml refresh`: catch up current-season data, rebuild features, and retrain."""

from __future__ import annotations

from typing import Annotated

import typer
from rich.markup import escape
from rich.table import Table

from sports_ml.cli import context
from sports_ml.config import get_settings
from sports_ml.core.data.concurrency import (
    MAX_PROVIDER_REQUESTS,
    MAX_SPORT_WORKERS,
    ConcurrencyLimits,
    default_sport_workers,
    make_budget,
)
from sports_ml.core.errors import UserInputError
from sports_ml.orchestration.refresh import (
    IngestionReport,
    SportRefreshResult,
    TrainingSummary,
    run_refresh,
)
from sports_ml.sports.registry import available_sports, get_plugin


def resolve_refresh_targets(sport: str | None, league: str) -> dict[str, str]:
    """Validate `--sport`/`--league` before any side effects; return `{slug: league}`.

    A single sport validates `--league` itself. With several sports, `--league` must be a league
    of at least one of them and is applied only to the plugins that offer it (others use "all").
    """
    if sport is None:
        slugs = available_sports()
    else:
        slug = sport.strip().lower()
        if slug not in available_sports():
            raise UserInputError(
                f"Unsupported sport '{sport}'. Expected one of: {', '.join(available_sports())}."
            )
        slugs = [slug]
    plugins = [get_plugin(slug) for slug in slugs]
    if len(plugins) == 1:
        return {plugins[0].slug: plugins[0].normalize_league(league)}

    requested = league.strip().lower()
    known = {lg for plugin in plugins for lg in plugin.leagues}
    if requested != "all" and requested not in known:
        for plugin in plugins:
            if plugin.leagues:
                plugin.normalize_league(league)  # raises the sport's own "unsupported league"
        raise UserInputError(f"Unsupported league '{league}'.")
    return {
        plugin.slug: plugin.normalize_league(league) if requested in plugin.leagues else "all"
        for plugin in plugins
    }


def render_refresh_summary(results: list[SportRefreshResult]) -> None:
    """Print the per-sport refresh table, per-sport notes, and the overall verdict."""
    console = context.console
    table = Table(title="Refresh summary")
    table.add_column("Sport", style="bold")
    table.add_column("Ingestion")
    table.add_column("Training")
    table.add_column("Data through", no_wrap=True)
    for result in results:
        training = result.training
        if result.ok and training is not None:
            train_cell = f"[green]ok[/green] ({training.stage1_events} games)"
            coverage = f"{training.min_event_date} → {training.max_event_date}"
        else:
            train_cell = "[red]failed[/red]" if result.error else "[dim]skipped[/dim]"
            coverage = "-"
        ingest_style = {"ok": "green", "ok with warnings": "yellow", "failed": "red"}[
            result.ingestion.outcome
        ]
        table.add_row(
            result.sport,
            f"[{ingest_style}]{result.ingestion.outcome}[/{ingest_style}]",
            train_cell,
            coverage,
        )
    console.print(table)

    for result in results:
        report = result.ingestion
        console.print(f"\n[bold]{result.sport}[/bold]")
        for note in report.notes:
            console.print(f"  {escape(note)}")
        for warning in report.warnings:
            console.print(f"  [yellow]warning:[/yellow] {escape(warning)}")
        for failure in report.required_failures:
            console.print(f"  [red]ingestion failure:[/red] {escape(failure)}")
        if result.training is not None:
            training = result.training
            console.print(
                f"  [green]Published[/green] {training.bundle_dir} "
                f"(version={training.version}, Stage 1 games={training.stage1_events}, "
                f"Stage 2 rows={training.stage2_rows})"
            )
        if result.error is not None:
            console.print(f"  [red]error:[/red] {escape(result.error)}")

    failed = [r.sport for r in results if not r.ok]
    if failed:
        console.print(f"\n[bold red]Refresh failed for: {', '.join(failed)}[/bold red]")
    else:
        console.print("\n[bold green]Refresh complete for all requested sports.[/bold green]")


def refresh_command(
    sport: Annotated[
        str | None,
        typer.Option(
            "--sport",
            "-s",
            help="Refresh one sport ('hockey', 'soccer', 'baseball', or 'football'); default all.",
        ),
    ] = None,
    league: Annotated[
        str,
        typer.Option(
            "--league", help="League filter (baseball: 'mlb'|'npb'|'all'; football: 'nfl')."
        ),
    ] = "all",
    version: Annotated[
        str,
        typer.Option("--version", help="Model artifact version tag to publish (and `latest`)."),
    ] = "v1",
    max_concurrent_sports: Annotated[
        int | None,
        typer.Option(
            "--max-concurrent-sports",
            help=(
                f"Refresh up to this many sports at once (1-{MAX_SPORT_WORKERS}; default "
                f"{MAX_SPORT_WORKERS}, capped at the CPU count). Each sport still ingests, "
                "checks, trains and publishes in order, and a failing sport never affects "
                "another. 1 forces sequential."
            ),
        ),
    ] = None,
    max_concurrent_requests: Annotated[
        int,
        typer.Option(
            "--max-concurrent-requests",
            help=(
                f"Opt-in: allow up to this many simultaneous requests per data provider "
                f"(1-{MAX_PROVIDER_REQUESTS}) during ingestion. 1 keeps the sequential default."
            ),
        ),
    ] = 1,
) -> None:
    """Catch up current-season data, rebuild Gold features, and retrain Stage 1 and Stage 2.

    Sports refresh concurrently by default (`--max-concurrent-sports 1` forces sequential);
    training uses all completed history already in Silver. A sport whose required ingestion
    failed is not retrained, a refresh of a sport that is already being refreshed is rejected,
    and the command exits nonzero if any sport fails.
    """
    with context.usage_errors():
        # Validated before any ingestion, training or publication.
        limits = ConcurrencyLimits(
            provider_requests=max_concurrent_requests,
            sport_workers=(
                max_concurrent_sports
                if max_concurrent_sports is not None
                else default_sport_workers()
            ),
        )
        leagues = resolve_refresh_targets(sport, league)
    budget = make_budget(limits)
    settings = get_settings()
    console = context.console

    def ingest(slug: str, report: IngestionReport) -> None:
        console.print(f"[bold cyan]Refreshing {slug}: ingesting current season...[/bold cyan]")
        get_plugin(slug).refresh_ingest(
            settings, league=leagues[slug], report=report, console=console, budget=budget
        )

    def train(slug: str) -> TrainingSummary:
        console.print(
            f"[bold cyan]Refreshing {slug}: rebuilding features and training...[/bold cyan]"
        )
        return get_plugin(slug).train(
            settings,
            version=version,
            include_stage2=True,
            require_stage2=True,
            auto_ingest=False,
            league=leagues[slug],
            console=console,
        )

    results = run_refresh(
        list(leagues), ingest, train, budget=budget, lock_dir=settings.paths.artifacts_dir
    )
    render_refresh_summary(results)
    if any(not result.ok for result in results):
        raise typer.Exit(code=1)
