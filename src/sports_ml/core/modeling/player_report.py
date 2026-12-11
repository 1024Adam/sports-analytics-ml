"""Pregame player-impact report calculations.

The report consumes explicit saved snapshots.  It never reads completed box scores or
synthesizes missing pregame counterfactuals.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl
from rich.console import Console
from rich.table import Table

from sports_ml.config import Settings
from sports_ml.core.errors import UserInputError


@dataclass(frozen=True)
class PlayerImpactRow:
    """One ranked player's average model-sensitivity estimate."""

    player_id: str
    player_name: str
    team: str
    average_change_pp: float
    eligible_games: int
    availability: str | None = None


@dataclass(frozen=True)
class PlayerImpactReport:
    """Stable reporting contract returned to every sport plugin."""

    sport: str
    position: str
    team: str | None
    rows: tuple[PlayerImpactRow, ...]
    missing_snapshots: int = 0


def build_player_impact_report(
    snapshot: pl.DataFrame,
    *,
    sport: str,
    position: str,
    team: str | None = None,
) -> PlayerImpactReport:
    """Filter and rank explicit pregame player counterfactual snapshots.

    Required columns are `player_id`, `player_name`, `team`, `position`,
    `pregame_team_win_prob`, and `replacement_team_win_prob`.  A row is eligible
    only when both probabilities are non-null.  The change is computed as
    `pregame - replacement`, in percentage points.
    """
    required = {
        "player_id",
        "player_name",
        "team",
        "position",
        "pregame_team_win_prob",
        "replacement_team_win_prob",
    }
    missing = required.difference(snapshot.columns)
    if missing:
        raise UserInputError(
            "Pregame player-impact snapshot is missing required columns: "
            + ", ".join(sorted(missing))
        )

    filtered = snapshot.filter(
        pl.col("position").cast(pl.Utf8).str.to_uppercase() == position.strip().upper()
    )
    if team is not None:
        filtered = filtered.filter(
            pl.col("team").cast(pl.Utf8).str.to_uppercase() == team.strip().upper()
        )

    complete = filtered.filter(
        pl.col("pregame_team_win_prob").is_not_null()
        & pl.col("replacement_team_win_prob").is_not_null()
    ).with_columns(
        (
            (
                pl.col("pregame_team_win_prob").cast(pl.Float64)
                - pl.col("replacement_team_win_prob").cast(pl.Float64)
            )
            * 100.0
        ).alias("_impact_pp")
    )
    missing_count = filtered.height - complete.height
    if complete.is_empty():
        raise UserInputError(
            f"No eligible pregame player-impact rows for sport '{sport}', "
            f"position '{position.upper()}'"
            + (f", team '{team.upper()}'" if team is not None else "")
            + "."
        )

    availability_col = "availability" if "availability" in complete.columns else None
    aggregates = (
        complete.group_by(["player_id", "player_name", "team"])
        .agg(
            pl.col("_impact_pp").mean().alias("average_change_pp"),
            pl.len().alias("eligible_games"),
            *(
                [pl.col(availability_col).drop_nulls().first().alias("availability")]
                if availability_col is not None
                else []
            ),
        )
        .sort(["average_change_pp", "player_name", "team"], descending=[True, False, False])
    )

    rows = tuple(
        PlayerImpactRow(
            player_id=str(row["player_id"]),
            player_name=str(row["player_name"]),
            team=str(row["team"]),
            average_change_pp=float(row["average_change_pp"]),
            eligible_games=int(row["eligible_games"]),
            availability=(
                str(row["availability"])
                if availability_col is not None and row["availability"] is not None
                else None
            ),
        )
        for row in aggregates.iter_rows(named=True)
    )
    return PlayerImpactReport(
        sport=sport,
        position=position.upper(),
        team=team.upper() if team is not None else None,
        rows=rows,
        missing_snapshots=missing_count,
    )


def rank_player_impacts(
    snapshot: pl.DataFrame,
    *,
    position: str,
    team: str | None = None,
) -> tuple[PlayerImpactRow, ...]:
    """Convenience wrapper for tests and downstream integrations."""
    return build_player_impact_report(
        snapshot,
        sport="",
        position=position,
        team=team,
    ).rows


def render_player_impact_report(console: Console, report: PlayerImpactReport) -> None:
    """Render ranked model-sensitivity estimates; explicitly not causal impact."""
    scope = f"{report.position}"
    if report.team is not None:
        scope += f" / {report.team}"
    table = Table(title=f"Player Impact — {report.sport.upper()} — {scope}")
    table.add_column("Player")
    table.add_column("Team")
    table.add_column("Avg win-prob change (pp)", justify="right")
    table.add_column("Eligible games", justify="right")
    table.add_column("Availability")
    for row in report.rows:
        table.add_row(
            row.player_name,
            row.team,
            f"{row.average_change_pp:+.2f}",
            str(row.eligible_games),
            row.availability or "—",
        )
    console.print(table)
    if report.missing_snapshots:
        console.print(
            f"[yellow]Excluded {report.missing_snapshots} row(s) missing pregame snapshots "
            "or replacement probabilities.[/yellow]"
        )
    console.print(
        "[dim]Model sensitivity only: counterfactual impact versus a position-level "
        "replacement baseline; not a causal estimate of player value.[/dim]"
    )


def run_saved_player_report(
    settings: Settings,
    console: Console,
    *,
    sport: str,
    position: str,
    team: str | None,
) -> PlayerImpactReport:
    """Read the sport's explicit pregame snapshot ledger and render it."""
    path = settings.paths.predictions_dir / f"{sport}_player_report_snapshots.parquet"
    if not path.exists():
        raise UserInputError(
            f"Sport '{sport}' has no saved pregame player-impact snapshots. "
            "Run predictions with player coverage after snapshot support is enabled."
        )
    snapshot = pl.read_parquet(path)
    report = build_player_impact_report(
        snapshot,
        sport=sport,
        position=position,
        team=team,
    )
    render_player_impact_report(console, report)
    return report
