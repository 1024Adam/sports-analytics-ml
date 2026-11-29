"""`sports-ml compact-cache`."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.table import Table

from sports_ml.cli import context
from sports_ml.config import get_settings
from sports_ml.core.data.cache import compact_raw_cache_directory


def _format_bytes(num_bytes: int) -> str:
    """Format byte count as human-readable KB / MB / GB string."""
    if num_bytes >= 1024 * 1024 * 1024:
        return f"{num_bytes / (1024 * 1024 * 1024):.2f} GB"
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.2f} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes} B"


def compact_cache_command(
    data_dir: Annotated[
        Path | None,
        typer.Option(
            "--data-dir",
            help="Base data directory (defaults to configured data/ directory).",
        ),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Preview files to compact and space savings without modifying disk.",
        ),
    ] = False,
) -> None:
    """Compact uncompressed raw caches (.csv/.json -> .gz) and deduplicate MoneyPuck team CSVs."""
    settings = get_settings()
    if data_dir is not None:
        raw_dir = (data_dir / "raw") if (data_dir / "raw").exists() else data_dir
    else:
        raw_dir = settings.paths.raw_dir

    report = compact_raw_cache_directory(raw_dir, dry_run=dry_run)
    pct_saved = (
        (100.0 * report.bytes_saved / report.bytes_before) if report.bytes_before > 0 else 0.0
    )

    mode_label = "DRY RUN" if dry_run else "COMPLETED"
    table = Table(title=f"Raw Cache Storage Compaction ({mode_label})")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right", style="bold green")

    table.add_row("Target Directory", str(raw_dir))
    table.add_row("Files Compacted (.gz)", str(report.files_compacted))
    table.add_row("Duplicate Files Removed", str(report.duplicates_removed))
    table.add_row(
        "Size Before",
        f"{_format_bytes(report.bytes_before)} ({report.bytes_before:,} B)",
    )
    table.add_row(
        "Size After",
        f"{_format_bytes(report.bytes_after)} ({report.bytes_after:,} B)",
    )
    table.add_row(
        "Disk Space Reclaimed",
        f"{_format_bytes(report.bytes_saved)} ({pct_saved:.1f}%)",
    )
    context.console.print(table)
