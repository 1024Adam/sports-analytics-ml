"""Golden digests for football feature builders (Phase 5 split regression guard)."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import polars as pl
import pytest

from sports_ml.sports.football.features import (
    build_availability_features,
    build_football_stage1_features,
    build_football_stage2_features,
    build_micro_team_features,
    build_qb_features,
    build_team_rolling_features,
)
from sports_ml.sports.football.features.availability import StartProbabilityTracker
from sports_ml.sports.football.features.team import TeamFeatureConfig
from sports_ml.sports.football.ingestion import (
    build_player_pbp_micro_logs,
    build_team_pbp_micro_logs,
)
from tests.golden.digest import digest
from tests.sports.football.features.test_football_weather_availability import (
    avail_frame,
    avail_row,
    pid,
    snap_logs,
    team_games,
)
from tests.sports.football.synthetic import (
    SyntheticSilver,
    build_synthetic_player_logs,
    build_synthetic_silver,
    player_ids,
    qb_ids,
)
from tests.sports.football.synthetic_pbp import build_synthetic_ngs, build_synthetic_pbp

MICRO_SEASONS = (2014, 2015, 2016, 2017)


@pytest.fixture(scope="module")
def silver() -> SyntheticSilver:
    return build_synthetic_silver(future_weeks=1, backup_starts=frozenset({(2022, 3, "BUF")}))


@pytest.fixture(scope="module")
def micro_silver() -> SyntheticSilver:
    return build_synthetic_silver(seasons=MICRO_SEASONS, future_weeks=1)


@pytest.fixture(scope="module")
def micro_logs(micro_silver: SyntheticSilver) -> pl.DataFrame:
    ngs = build_synthetic_ngs(micro_silver)
    return build_team_pbp_micro_logs(
        build_synthetic_pbp(micro_silver),
        micro_silver.games,
        ngs_passing=ngs["passing"],
        ngs_rushing=ngs["rushing"],
        ngs_receiving=ngs["receiving"],
    )


@pytest.fixture(scope="module")
def player_micro(micro_silver: SyntheticSilver) -> pl.DataFrame:
    ngs = build_synthetic_ngs(micro_silver)
    return build_player_pbp_micro_logs(
        build_synthetic_pbp(micro_silver),
        micro_silver.games,
        ngs_rushing=ngs["rushing"],
        ngs_receiving=ngs["receiving"],
    )


# ----------------------------------------------------------------------------- team rolling


def test_team_rolling_default(silver: SyntheticSilver) -> None:
    out = build_team_rolling_features(silver.games, silver.team_logs)
    assert digest(out) == "e9179e3c6afd2a8c"


def test_team_rolling_with_continuity_and_config(silver: SyntheticSilver) -> None:
    team_rows = silver.team_logs.select("game_id", "team").head(40)
    n = team_rows.height
    continuity = team_rows.with_columns(
        pl.Series("roster_continuity", [0.3 + 0.015 * i for i in range(n)]),
        pl.Series("prior_season_weight", [0.4 + 0.01 * i for i in range(n)]),
    )
    cfg = TeamFeatureConfig(
        k_team_games=5.0,
        ewma_alpha=0.4,
        prior_weight_min=0.2,
        prior_weight_max=0.7,
        ridge_lambda=3.0,
    )
    out = build_team_rolling_features(
        silver.games, silver.team_logs, roster_continuity=continuity, config=cfg
    )
    assert digest(out) == "aaff0a0b35fd42e0"


# ----------------------------------------------------------------------------- QB


def test_qb_features_default(silver: SyntheticSilver) -> None:
    assert digest(build_qb_features(silver.games, silver.qb_logs)) == "b1b027e969c43b97"


def test_qb_features_with_draft_and_overrides(silver: SyntheticSilver) -> None:
    games = silver.games.sort("start_time_utc")
    target = games.filter(pl.col("season") == 2022)["game_id"][0]
    team = str(games.filter(pl.col("game_id") == target)["home_team"][0])
    future = games.filter(pl.col("game_state") != "FINAL")
    fut_team = str(future["home_team"][0])
    draft = pl.DataFrame(
        {
            "gsis_id": [f"00-{777_001:07d}", f"00-{qb_ids('BUF')[0]:07d}", "bad-id"],
            "season": [2022, 2021, None],
            "round": [1, 3, None],
            "pick": [1, 75, None],
        }
    )
    starters = pl.DataFrame(
        {
            "game_id": [target, future["game_id"][0], future["game_id"][0]],
            "team": [team, fut_team, str(future["away_team"][0])],
            "qb_id": [777_001, qb_ids(fut_team)[1], None],
        },
        schema={"game_id": pl.Int64, "team": pl.Utf8, "qb_id": pl.Int64},
    )
    out = build_qb_features(silver.games, silver.qb_logs, draft_picks=draft, starting_qbs=starters)
    assert digest(out) == "bc4f4b922356a090"


# ----------------------------------------------------------------------------- availability


def _avail_inputs(silver: SyntheticSilver) -> tuple[pl.DataFrame, pl.DataFrame]:
    snaps = snap_logs(silver, no_snaps=frozenset())
    games = team_games(silver, "BUF")
    rows: list[dict[str, Any]] = []
    for g in games[:10]:
        stamp = g["start_time_utc"] - timedelta(days=2)
        rows.append(
            avail_row(g, "BUF", pid("BUF", "OL3"), "injury_report", stamp, report="Questionable")
        )
        rows.append(
            avail_row(
                g,
                "BUF",
                pid("BUF", "DE1"),
                "injury_report",
                stamp,
                position="DE",
                practice="Limited Participation",
            )
        )
        rows.append(
            avail_row(
                g,
                "BUF",
                pid("BUF", "QB1"),
                "depth_chart",
                stamp,
                position="QB",
                rank=1,
            )
        )
        rows.append(
            avail_row(
                g,
                "BUF",
                pid("BUF", "QB2"),
                "depth_chart",
                stamp,
                position="QB",
                rank=2,
            )
        )
    target = games[6]
    rows.append(
        avail_row(
            target,
            "BUF",
            pid("BUF", "OL1"),
            "inactives",
            target["start_time_utc"] - timedelta(minutes=90),
            inactive=True,
        )
    )
    rows.append(
        avail_row(
            target,
            "BUF",
            pid("BUF", "CB1"),
            "injury_report",
            target["start_time_utc"] - timedelta(hours=5),
            position="CB",
            report="Out",
        )
    )
    return snaps, avail_frame(rows)


def test_availability_without_snapshots(silver: SyntheticSilver) -> None:
    out = build_availability_features(silver.games, snap_logs(silver), None)
    assert digest(out) == "f9b73de1d5beb357"


def test_availability_with_snapshots_and_as_of(silver: SyntheticSilver) -> None:
    snaps, avail = _avail_inputs(silver)
    tracker = StartProbabilityTracker()
    full = build_availability_features(silver.games, snaps, avail, tracker_out=tracker)
    as_of = team_games(silver, "BUF")[8]["start_time_utc"]
    early = build_availability_features(silver.games, snaps, avail, as_of_time_utc=as_of)
    assert digest([full, tracker.counts, early]) == "03a348b877d24055"


def test_availability_without_snap_logs(silver: SyntheticSilver) -> None:
    _, avail = _avail_inputs(silver)
    assert digest(build_availability_features(silver.games, None, avail)) == "f9b73de1d5beb357"


# ----------------------------------------------------------------------------- micro


def test_micro_team_features_default(
    micro_silver: SyntheticSilver, micro_logs: pl.DataFrame
) -> None:
    assert digest(build_micro_team_features(micro_silver.games, micro_logs)) == "ba04ea804814e529"


def test_micro_team_features_params_and_empty(
    micro_silver: SyntheticSilver, micro_logs: pl.DataFrame
) -> None:
    tuned = build_micro_team_features(micro_silver.games, micro_logs, k_games=4.0, window=3)
    empty = build_micro_team_features(micro_silver.games, None)
    assert digest([tuned, empty]) == "5bf2f0da82f463d0"


def test_micro_team_features_missing_columns_raise(
    micro_silver: SyntheticSilver, micro_logs: pl.DataFrame
) -> None:
    with pytest.raises(ValueError, match="Micro logs are missing required columns"):
        build_micro_team_features(micro_silver.games, micro_logs.drop("rz_epa"))


# ----------------------------------------------------------------------------- stage 2 players


def test_stage2_basic(silver: SyntheticSilver) -> None:
    players = build_synthetic_player_logs(silver)
    gold = build_football_stage1_features(silver.games, silver.team_logs, silver.qb_logs)
    out = build_football_stage2_features(silver.games, players, silver.team_logs, stage1_df=gold)
    assert digest(out) == "979552a58ba74c29"


def test_stage2_all_inputs(micro_silver: SyntheticSilver, player_micro: pl.DataFrame) -> None:
    silver = micro_silver
    players = build_synthetic_player_logs(silver)
    future = silver.games.filter(pl.col("game_state") != "FINAL").sort("start_time_utc")
    fut_game = future.row(0, named=True)
    fut_home = str(fut_game["home_team"])
    final = silver.games.filter(pl.col("game_state") == "FINAL").sort("start_time_utc")
    mid = final.row(100, named=True)
    availability = avail_frame(
        [
            avail_row(
                fut_game,
                fut_home,
                player_ids(fut_home)["WR1"],
                "injury_report",
                fut_game["start_time_utc"] - timedelta(hours=30),
                position="WR",
                report="Doubtful",
            ),
            avail_row(
                fut_game,
                fut_home,
                player_ids(fut_home)["RB1"],
                "injury_report",
                fut_game["start_time_utc"] - timedelta(hours=30),
                position="RB",
                practice="Did Not Participate",
            ),
            avail_row(
                fut_game,
                fut_home,
                player_ids(fut_home)["TE1"],
                "inactives",
                fut_game["start_time_utc"] - timedelta(minutes=95),
                position="TE",
                inactive=True,
            ),
            avail_row(
                mid,
                str(mid["home_team"]),
                player_ids(str(mid["home_team"]))["WR2"],
                "injury_report",
                mid["start_time_utc"] - timedelta(hours=30),
                position="WR",
                report="Questionable",
            ),
            avail_row(
                mid,
                str(mid["home_team"]),
                player_ids(str(mid["home_team"]))["WR3"],
                "injury_report",
                mid["start_time_utc"] - timedelta(hours=1),
                position="WR",
                report="Out",
            ),
        ]
    )
    draft = pl.DataFrame(
        {
            "gsis_id": [f"00-{player_ids(fut_home)['WR1']:07d}", "bad", None],
            "season": [2020, 2020, 2020],
            "pick": [5, 6, 7],
        }
    )
    starters = pl.DataFrame(
        {
            "game_id": [fut_game["game_id"]],
            "team": [fut_home],
            "qb_id": [777_001],
        },
        schema={"game_id": pl.Int64, "team": pl.Utf8, "qb_id": pl.Int64},
    )
    environment = silver.games.select("game_id").with_columns(
        (pl.col("game_id") % 7).cast(pl.Float64).mul(0.1).alias("env_passing_penalty")
    )
    gold = build_football_stage1_features(silver.games, silver.team_logs, silver.qb_logs)
    out = build_football_stage2_features(
        silver.games,
        players,
        silver.team_logs,
        availability=availability,
        draft_picks=draft,
        stage1_df=gold,
        as_of_time_utc=fut_game["start_time_utc"] - timedelta(hours=40),
        starting_qbs=starters,
        environment=environment,
        player_micro=player_micro,
    )
    assert digest(out) == "69ed35d60b2af41d"
