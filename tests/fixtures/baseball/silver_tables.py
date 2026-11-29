"""Deterministic synthetic baseball Silver tables and predictor builders shared across tests."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import polars as pl

from sports_ml.config import get_settings
from sports_ml.core.modeling.registry import ModelMetadata
from sports_ml.sports.baseball.models import (
    BaseballMatchupPredictor,
    Stage1BaseballGameModel,
    Stage2BaseballPlayerModel,
    build_and_persist_baseball_gold_features,
)


def build_synthetic_baseball_silver_tables() -> tuple[
    pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame
]:
    """Build deterministic multi-game MLB (with doubleheader) + NPB Silver tables."""
    games_rows: list[dict[str, Any]] = [
        # Game 1: Opening Day MLB (LAD vs SDP)
        {
            "sport": "baseball",
            "league": "MLB",
            "sub_league": "NL",
            "season": 2025,
            "game_id": 1001,
            "event_seq": 1,
            "game_date": date(2025, 5, 1),
            "start_time_utc": datetime(2025, 5, 1, 20, 0, tzinfo=UTC),
            "home_team": "LAD",
            "away_team": "SDP",
            "venue_id": "MLB_LAD",
            "is_dome_or_retractable": False,
            "is_neutral_or_regional_venue": False,
            "uses_dh": True,
            "game_state": "FINAL",
            "home_sp_id": 501,
            "away_sp_id": 601,
            "home_sp_hand": "R",
            "away_sp_hand": "R",
            "home_runs": 6,
            "away_runs": 2,
            "outcome_1x2": 0,
            "home_win": 1,
            "is_tie": 0,
        },
        # Game 2: Next Day MLB (LAD vs SDP)
        {
            "sport": "baseball",
            "league": "MLB",
            "sub_league": "NL",
            "season": 2025,
            "game_id": 1002,
            "event_seq": 1,
            "game_date": date(2025, 5, 2),
            "start_time_utc": datetime(2025, 5, 2, 20, 0, tzinfo=UTC),
            "home_team": "LAD",
            "away_team": "SDP",
            "venue_id": "MLB_LAD",
            "is_dome_or_retractable": False,
            "is_neutral_or_regional_venue": False,
            "uses_dh": True,
            "game_state": "FINAL",
            "home_sp_id": 502,
            "away_sp_id": 602,
            "home_sp_hand": "L",
            "away_sp_hand": "R",
            "home_runs": 4,
            "away_runs": 3,
            "outcome_1x2": 0,
            "home_win": 1,
            "is_tie": 0,
        },
        # Game 3: Doubleheader Game 1 on May 3 (event_seq = 1)
        {
            "sport": "baseball",
            "league": "MLB",
            "sub_league": "NL",
            "season": 2025,
            "game_id": 1003,
            "event_seq": 1,
            "game_date": date(2025, 5, 3),
            "start_time_utc": datetime(2025, 5, 3, 17, 0, tzinfo=UTC),
            "home_team": "LAD",
            "away_team": "SDP",
            "venue_id": "MLB_LAD",
            "is_dome_or_retractable": False,
            "is_neutral_or_regional_venue": False,
            "uses_dh": True,
            "game_state": "FINAL",
            "home_sp_id": 501,
            "away_sp_id": 601,
            "home_sp_hand": "R",
            "away_sp_hand": "R",
            "home_runs": 5,
            "away_runs": 1,
            "outcome_1x2": 0,
            "home_win": 1,
            "is_tie": 0,
        },
        # Game 4: Doubleheader Game 2 on May 3 (event_seq = 2)
        {
            "sport": "baseball",
            "league": "MLB",
            "sub_league": "NL",
            "season": 2025,
            "game_id": 1003,
            "event_seq": 2,
            "game_date": date(2025, 5, 3),
            "start_time_utc": datetime(2025, 5, 3, 22, 30, tzinfo=UTC),
            "home_team": "LAD",
            "away_team": "SDP",
            "venue_id": "MLB_LAD",
            "is_dome_or_retractable": False,
            "is_neutral_or_regional_venue": False,
            "uses_dh": True,
            "game_state": "FINAL",
            "home_sp_id": 502,
            "away_sp_id": 602,
            "home_sp_hand": "L",
            "away_sp_hand": "L",
            "home_runs": 2,
            "away_runs": 7,
            "outcome_1x2": 2,
            "home_win": 0,
            "is_tie": 0,
        },
        # Game 5: NPB August Koshien road-trip displacement game (HAN vs YOM at Kyocera Dome)
        {
            "sport": "baseball",
            "league": "NPB",
            "sub_league": "CL",
            "season": 2025,
            "game_id": 9000002001,
            "event_seq": 1,
            "game_date": date(2025, 8, 12),
            "start_time_utc": datetime(2025, 8, 12, 9, 0, tzinfo=UTC),
            "home_team": "HAN",
            "away_team": "YOM",
            "venue_id": "NPB_KYOCERA_DOME",
            "is_dome_or_retractable": True,
            "is_neutral_or_regional_venue": True,
            "uses_dh": False,
            "game_state": "FINAL",
            "home_sp_id": 9001,
            "away_sp_id": 9002,
            "home_sp_hand": "R",
            "away_sp_hand": "R",
            "home_runs": 2,
            "away_runs": 2,
            "outcome_1x2": 1,
            "home_win": 0,
            "is_tie": 1,
        },
    ]

    team_rows: list[dict[str, Any]] = []
    pitcher_rows: list[dict[str, Any]] = []
    batter_rows: list[dict[str, Any]] = []

    for g in games_rows:
        gid = g["game_id"]
        seq = g["event_seq"]
        gdate = g["game_date"]
        gutc = g["start_time_utc"]
        lg = g["league"]
        for is_home in (True, False):
            t_code = g["home_team"] if is_home else g["away_team"]
            o_code = g["away_team"] if is_home else g["home_team"]
            r_for = g["home_runs"] if is_home else g["away_runs"]
            r_ag = g["away_runs"] if is_home else g["home_runs"]
            sp_id = g["home_sp_id"] if is_home else g["away_sp_id"]
            sp_hand = g["home_sp_hand"] if is_home else g["away_sp_hand"]
            rp_id = sp_id + 50

            team_rows.append(
                {
                    "game_id": gid,
                    "event_seq": seq,
                    "game_date": gdate,
                    "start_time_utc": gutc,
                    "season": 2025,
                    "league": lg,
                    "team": t_code,
                    "opponent": o_code,
                    "is_home": is_home,
                    "runs_for": r_for,
                    "runs_against": r_ag,
                    "hits_for": r_for + 4,
                    "hits_against": r_ag + 4,
                    "doubles_for": 2,
                    "triples_for": 0,
                    "hr_for": 1,
                    "hr_against": 1,
                    "bb_for": 3,
                    "bb_against": 3,
                    "k_for": 8,
                    "k_against": 8,
                    "hbp_for": 0,
                    "sf_for": 0,
                    "pa_for": 38,
                    "outs_pitched": 27,
                    "lob_for": 6,
                    "errors_committed": 0,
                    "bullpen_outs_pitched": 9,
                    "bullpen_pitches": 42,
                    "bullpen_er": 1,
                    "team_woba": 0.330 if r_for >= r_ag else 0.290,
                    "opp_woba": 0.290 if r_for >= r_ag else 0.330,
                    "team_xwoba": 0.335,
                    "opp_xwoba": 0.295,
                    "has_statcast_metrics": lg == "MLB",
                }
            )

            # Starter + Reliever
            pitcher_rows.append(
                {
                    "game_id": gid,
                    "event_seq": seq,
                    "game_date": gdate,
                    "start_time_utc": gutc,
                    "season": 2025,
                    "league": lg,
                    "player_id": sp_id,
                    "player_name": f"SP {sp_id}",
                    "team": t_code,
                    "opponent": o_code,
                    "is_home": is_home,
                    "pitch_hand": sp_hand,
                    "is_starter": True,
                    "outs_pitched": 18,
                    "innings_pitched": 6.0,
                    "batters_faced": 24,
                    "pitches_thrown": 95,
                    "strikes_thrown": 64,
                    "hits_allowed": 5,
                    "runs_allowed": r_ag,
                    "er_allowed": max(0, r_ag - 1),
                    "hr_allowed": 1,
                    "bb_allowed": 2,
                    "ibb_allowed": 0,
                    "hbp_allowed": 0,
                    "k_recorded": 7,
                    "gb_count": 8,
                    "fb_count": 5,
                    "ld_count": 3,
                    "quality_start": 1,
                    "xwoba_against": 0.285,
                    "barrel_pct_against": 0.06,
                    "swstr_pct": 0.135,
                    "avg_fastball_velo": 95.5,
                }
            )
            pitcher_rows.append(
                {
                    "game_id": gid,
                    "event_seq": seq,
                    "game_date": gdate,
                    "start_time_utc": gutc,
                    "season": 2025,
                    "league": lg,
                    "player_id": rp_id,
                    "player_name": f"Closer {rp_id}",
                    "team": t_code,
                    "opponent": o_code,
                    "is_home": is_home,
                    "pitch_hand": "R",
                    "is_starter": False,
                    "outs_pitched": 9,
                    "innings_pitched": 3.0,
                    "batters_faced": 11,
                    "pitches_thrown": 32,
                    "strikes_thrown": 22,
                    "hits_allowed": 2,
                    "runs_allowed": 1,
                    "er_allowed": 1,
                    "hr_allowed": 0,
                    "bb_allowed": 1,
                    "ibb_allowed": 0,
                    "hbp_allowed": 0,
                    "k_recorded": 4,
                    "gb_count": 3,
                    "fb_count": 2,
                    "ld_count": 1,
                    "quality_start": 0,
                    "xwoba_against": 0.270,
                    "barrel_pct_against": 0.04,
                    "swstr_pct": 0.150,
                    "avg_fastball_velo": 97.2,
                }
            )

            # 9 Starting Batters
            base_bid = (
                (1000 if t_code == "LAD" else 2000) if lg == "MLB" else (3000 if is_home else 4000)
            )
            for slot in range(1, 10):
                bid = base_bid + slot
                batter_rows.append(
                    {
                        "game_id": gid,
                        "event_seq": seq,
                        "game_date": gdate,
                        "start_time_utc": gutc,
                        "season": 2025,
                        "league": lg,
                        "player_id": bid,
                        "player_name": f"{t_code} Batter {slot}",
                        "team": t_code,
                        "opponent": o_code,
                        "is_home": is_home,
                        "bat_side": "L" if slot <= 5 else "R",
                        "batting_order_slot": slot,
                        "position_group": "OF",
                        "is_starter": True,
                        "pa": 4,
                        "ab": 3,
                        "hits": 1,
                        "singles": 1 if slot != 4 else 0,
                        "doubles": 0,
                        "triples": 0,
                        "hr": 1 if slot == 4 else 0,
                        "total_bases": 4 if slot == 4 else 1,
                        "runs": 1 if slot <= r_for else 0,
                        "rbi": 1 if slot <= r_for else 0,
                        "bb": 1,
                        "ibb": 0,
                        "hbp": 0,
                        "k": 1,
                        "sf": 0,
                        "sb": 0,
                        "cs": 0,
                        "woba_num": 2.791 if slot == 4 else 1.578,
                        "xwoba": 0.365,
                        "hard_hit_rate": 0.45,
                        "barrel_rate": 0.11,
                    }
                )

    return (
        pl.DataFrame(games_rows),
        pl.DataFrame(team_rows),
        pl.DataFrame(pitcher_rows),
        pl.DataFrame(batter_rows),
    )


def build_baseball_predictor(tmp_path: Path) -> BaseballMatchupPredictor:
    """Persist synthetic Silver tables under `tmp_path`, build Gold features and fit a predictor."""
    settings = get_settings(root_dir=tmp_path)
    silver_dir = settings.paths.silver_dir / "baseball"
    silver_dir.mkdir(parents=True)
    games_df, team_df, pitcher_df, batter_df = build_synthetic_baseball_silver_tables()
    games_df.write_parquet(silver_dir / "games.parquet")
    team_df.write_parquet(silver_dir / "team_game_logs.parquet")
    pitcher_df.write_parquet(silver_dir / "pitcher_game_logs.parquet")
    batter_df.write_parquet(silver_dir / "batter_game_logs.parquet")
    s1_df, s2_bat, s2_pit = build_and_persist_baseball_gold_features(settings)
    stage1 = Stage1BaseballGameModel().fit(s1_df)
    stage2 = Stage2BaseballPlayerModel().fit(s2_bat, s2_pit)
    metadata = ModelMetadata(
        sport="baseball",
        model_version="golden",
        stage1_feature_columns=[],
        stage1_feature_dtypes={},
        schema_sha256="x",
        min_event_date="2025-05-01",
        max_event_date="2025-08-12",
        total_events=5,
        git_commit_sha="deadbeef",
        validation_metrics={},
    )
    return BaseballMatchupPredictor(
        metadata=metadata, stage1_model=stage1, stage2_model=stage2, settings=settings
    )
