"""Golden digests for the football nflverse ingestor and Silver reconciler (Phase 5 guard)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl

from sports_ml.sports.football.ingestion import (
    FootballSilverReconciler,
    NflverseClient,
    NflverseIngestor,
    build_availability_snapshots,
    build_games_frame,
    build_player_game_logs,
    build_qb_game_logs,
    build_snap_game_logs,
    build_team_game_logs,
)
from tests.fixtures.football.nflverse import (
    QB_WAS,
    nflverse_routes,
    nflverse_transport,
    pbp_frame,
    player_stats_frame,
    players_frame,
    schedule_frame,
    snap_counts_frame,
    was_availability_inputs,
)
from tests.fixtures.football.synthetic import build_synthetic_silver
from tests.fixtures.football.synthetic_pbp import build_synthetic_ngs, build_synthetic_pbp
from tests.golden.digest import digest


def _silver_tables(rec: FootballSilverReconciler) -> dict[str, pl.DataFrame | None]:
    paths = {
        "games": rec.games_path,
        "team": rec.team_logs_path,
        "qb": rec.qb_logs_path,
        "player": rec.player_logs_path,
        "snap": rec.snap_logs_path,
        "team_micro": rec.team_micro_path,
        "player_micro": rec.player_micro_path,
        "availability": rec.availability_path,
    }
    return {name: pl.read_parquet(p) if p.exists() else None for name, p in paths.items()}


def _full_snap_counts() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "game_id": ["2023_01_ARI_WAS"] * 3,
            "season": [2023] * 3,
            "week": [1] * 3,
            "team": ["WAS"] * 3,
            "position": ["QB", "T", "CB"],
            "pfr_player_id": ["P_QB", "P_LT", "P_CB"],
            "offense_snaps": [60.0, 60.0, 0.0],
            "offense_pct": [0.97, 0.97, 0.0],
            "defense_snaps": [0.0, 0.0, 55.0],
            "defense_pct": [0.0, 0.0, 0.9],
        }
    )


def _snap_players() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "gsis_id": [QB_WAS, "00-0031111", "00-0032222"],
            "pfr_id": ["P_QB", "P_LT", "P_CB"],
        }
    )


def _modern_depth() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "dt": ["2023-09-06T12:00:00Z", "2023-09-06T12:00:00Z"],
            "team": ["WAS", "WAS"],
            "gsis_id": [QB_WAS, "00-0031111"],
            "pos_abb": ["QB", "LT"],
            "pos_rank": [1, 1],
        }
    )


def test_ingest_full_season(tmp_path: Path) -> None:
    client = NflverseClient(tmp_path / "raw", transport=nflverse_transport(nflverse_routes()))
    rec = FootballSilverReconciler(tmp_path / "silver")
    report = NflverseIngestor(client, rec, active_season=2026).ingest(from_year=2023, to_year=2023)
    assert digest([report.model_dump(), _silver_tables(rec)]) == "81c7e1826b6e0e00"


def test_ingest_windowed_and_missing_assets(tmp_path: Path) -> None:
    routes = nflverse_routes()
    del routes[next(u for u in routes if "player_stats" in u or "stats_player" in u)]
    client = NflverseClient(tmp_path / "raw", transport=nflverse_transport(routes))
    rec = FootballSilverReconciler(tmp_path / "silver")
    report = NflverseIngestor(client, rec, active_season=2026).ingest(
        start_date=date(2023, 9, 10), end_date=date(2023, 9, 10)
    )
    assert digest([report.model_dump(), _silver_tables(rec)]) == "c504a45ab59adc0c"


def test_reconciler_methods_over_fixture_inputs(tmp_path: Path) -> None:
    rec = FootballSilverReconciler(tmp_path / "silver")
    pbp = pbp_frame()
    injuries, depth, weekly = was_availability_inputs()
    games = rec.reconcile_games(schedule_frame())
    out = {
        "games": games,
        "team": rec.reconcile_team_game_logs(pbp),
        "qb": rec.reconcile_qb_game_logs(pbp),
        "player": rec.reconcile_player_game_logs(
            player_stats_frame(),
            snap_counts_df=snap_counts_frame(),
            players_df=players_frame(),
            pbp_df=pbp,
        ),
        "snap": rec.reconcile_snap_game_logs(_full_snap_counts(), players_df=_snap_players()),
        "avail": rec.reconcile_availability(
            injuries_df=injuries, depth_charts_df=depth, weekly_rosters_df=weekly
        ),
        "read": rec.read_games(),
    }
    assert digest(out) == "79e65a8bac032ddc"


def test_pure_builders_over_fixture_inputs() -> None:
    games = build_games_frame(schedule_frame())
    pbp = pbp_frame()
    injuries, depth, weekly = was_availability_inputs()
    out = {
        "games": games,
        "team": build_team_game_logs(pbp, games),
        "qb": build_qb_game_logs(pbp, games),
        "player": build_player_game_logs(
            player_stats_frame(),
            games,
            snap_counts_df=snap_counts_frame(),
            players_df=players_frame(),
            pbp_df=pbp,
        ),
        "snap": build_snap_game_logs(_full_snap_counts(), _snap_players(), games),
        "snap_none": build_snap_game_logs(None, _snap_players(), games),
        "avail": build_availability_snapshots(
            games, injuries_df=injuries, depth_charts_df=depth, weekly_rosters_df=weekly
        ),
        "avail_modern": build_availability_snapshots(games, depth_charts_df=_modern_depth()),
        "avail_empty": build_availability_snapshots(games.head(0)),
    }
    assert digest(out) == "cd54bdd75df72bb5"


def test_micro_reconciliation(tmp_path: Path) -> None:
    silver = build_synthetic_silver(seasons=(2016, 2017), future_weeks=1)
    pbp = build_synthetic_pbp(silver)
    ngs = build_synthetic_ngs(silver)
    rec = FootballSilverReconciler(tmp_path / "silver")
    silver.games.write_parquet(rec.games_path)
    out = {
        "team": rec.reconcile_team_pbp_micro_logs(
            pbp,
            ngs_passing=ngs["passing"],
            ngs_rushing=ngs["rushing"],
            ngs_receiving=ngs["receiving"],
        ),
        "player": rec.reconcile_player_pbp_micro_logs(
            pbp, ngs_rushing=ngs["rushing"], ngs_receiving=ngs["receiving"]
        ),
    }
    assert digest(out) == "df6f09948fd27555"
