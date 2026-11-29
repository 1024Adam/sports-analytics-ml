"""Shared deterministic synthetic EPL data builders for soccer tests and golden snapshots."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from sports_ml.config import RANDOM_SEED
from sports_ml.core.features.ratings import compute_elo_1x2_probabilities


def write_offline_soccer_fixtures(raw_dir: Path) -> None:
    """Populate `data/raw/` with deterministic offline FPL, Understat, and Football-Data files."""
    fpl_dir = raw_dir / "fpl_api"
    summaries_dir = fpl_dir / "element_summaries"
    us_dir = raw_dir / "understat"
    fd_dir = raw_dir / "football_data"
    summaries_dir.mkdir(parents=True, exist_ok=True)
    us_dir.mkdir(parents=True, exist_ok=True)
    fd_dir.mkdir(parents=True, exist_ok=True)

    bootstrap: dict[str, list[dict[str, Any]]] = {
        "teams": [
            {"id": 1, "name": "Arsenal", "short_name": "ARS"},
            {"id": 2, "name": "Man City", "short_name": "MCI"},
            {"id": 3, "name": "Liverpool", "short_name": "LIV"},
            {"id": 4, "name": "Chelsea", "short_name": "CHE"},
        ],
        "elements": [
            {
                "id": 101,
                "first_name": "David",
                "second_name": "Raya",
                "web_name": "Raya",
                "team": 1,
                "element_type": 1,
                "status": "a",
                "chance_of_playing_next_round": 100,
                "minutes": 1080,
                "starts": 12,
            },
            {
                "id": 102,
                "first_name": "Bukayo",
                "second_name": "Saka",
                "web_name": "Saka",
                "team": 1,
                "element_type": 3,
                "status": "a",
                "chance_of_playing_next_round": 100,
                "penalties_order": 1,
                "corners_and_indirect_freekicks_order": 1,
                "minutes": 1050,
                "starts": 12,
            },
            {
                "id": 103,
                "first_name": "Kai",
                "second_name": "Havertz",
                "web_name": "Havertz",
                "team": 1,
                "element_type": 4,
                "status": "d",
                "chance_of_playing_next_round": 75,
                "minutes": 1020,
                "starts": 12,
            },
            {
                "id": 104,
                "first_name": "William",
                "second_name": "Saliba",
                "web_name": "Saliba",
                "team": 1,
                "element_type": 2,
                "status": "a",
                "chance_of_playing_next_round": 100,
                "minutes": 1080,
                "starts": 12,
            },
            {
                "id": 201,
                "first_name": "Ederson",
                "second_name": "Moraes",
                "web_name": "Ederson",
                "team": 2,
                "element_type": 1,
                "status": "a",
                "chance_of_playing_next_round": 100,
                "minutes": 1080,
                "starts": 12,
            },
            {
                "id": 202,
                "first_name": "Erling",
                "second_name": "Haaland",
                "web_name": "Haaland",
                "team": 2,
                "element_type": 4,
                "status": "a",
                "chance_of_playing_next_round": 100,
                "penalties_order": 1,
                "minutes": 1080,
                "starts": 12,
            },
            {
                "id": 203,
                "first_name": "Kevin",
                "second_name": "De Bruyne",
                "web_name": "De Bruyne",
                "team": 2,
                "element_type": 3,
                "status": "a",
                "chance_of_playing_next_round": 100,
                "corners_and_indirect_freekicks_order": 1,
                "minutes": 950,
                "starts": 11,
            },
            {
                "id": 204,
                "first_name": "Ruben",
                "second_name": "Dias",
                "web_name": "Dias",
                "team": 2,
                "element_type": 2,
                "status": "a",
                "chance_of_playing_next_round": 100,
                "minutes": 1020,
                "starts": 11,
            },
        ],
    }
    (fpl_dir / "bootstrap_static.json").write_text(json.dumps(bootstrap), encoding="utf-8")

    # Build 12 completed matches across 12 distinct dates + 1 upcoming match
    base_dt = datetime(2024, 8, 17, 14, 0, tzinfo=UTC)
    pairings = [
        (1, 2, 2, 1),
        (3, 4, 1, 1),
        (2, 3, 3, 1),
        (4, 1, 0, 2),
        (1, 3, 2, 2),
        (2, 4, 2, 0),
        (2, 1, 1, 1),
        (4, 3, 1, 2),
        (3, 2, 2, 1),
        (1, 4, 3, 0),
        (3, 1, 1, 2),
        (4, 2, 0, 3),
    ]
    fixtures = []
    for idx, (th, ta, sh, sa) in enumerate(pairings, start=1):
        dt = base_dt + timedelta(days=idx * 3)
        fixtures.append(
            {
                "id": idx,
                "event": idx,
                "kickoff_time": dt.isoformat().replace("+00:00", "Z"),
                "team_h": th,
                "team_a": ta,
                "team_h_score": sh,
                "team_a_score": sa,
                "finished": True,
            }
        )
    # Add two upcoming fixtures on 2024-10-05 and 2024-10-19
    fixtures.append(
        {
            "id": 13,
            "event": 13,
            "kickoff_time": "2024-10-05T14:00:00Z",
            "team_h": 1,
            "team_a": 2,
            "team_h_score": None,
            "team_a_score": None,
            "finished": False,
        }
    )
    fixtures.append(
        {
            "id": 14,
            "event": 14,
            "kickoff_time": "2024-10-19T14:00:00Z",
            "team_h": 3,
            "team_a": 1,
            "team_h_score": None,
            "team_a_score": None,
            "finished": False,
        }
    )
    (fpl_dir / "fixtures.json").write_text(json.dumps(fixtures), encoding="utf-8")

    # Write element summaries for ARS and MCI players across their completed matches
    for el in bootstrap["elements"]:
        pid = int(el["id"])
        t_id = int(el["team"])
        el_type = int(el["element_type"])
        hist = []
        for fx in fixtures:
            if not fx["finished"]:
                continue
            if fx["team_h"] != t_id and fx["team_a"] != t_id:
                continue
            was_h = fx["team_h"] == t_id
            opp_id = fx["team_a"] if was_h else fx["team_h"]
            if el_type == 1:
                hist.append(
                    {
                        "fixture": fx["id"],
                        "opponent_team": opp_id,
                        "was_home": was_h,
                        "kickoff_time": fx["kickoff_time"],
                        "minutes": 90,
                        "starts": 1,
                        "saves": 3,
                        "goals_conceded": fx["team_a_score"] if was_h else fx["team_h_score"],
                        "clean_sheets": 1
                        if (fx["team_a_score"] if was_h else fx["team_h_score"]) == 0
                        else 0,
                        "expected_goals_conceded": "1.20",
                    }
                )
            else:
                hist.append(
                    {
                        "fixture": fx["id"],
                        "opponent_team": opp_id,
                        "was_home": was_h,
                        "kickoff_time": fx["kickoff_time"],
                        "minutes": 88,
                        "starts": 1,
                        "goals_scored": 1 if el_type in (3, 4) else 0,
                        "assists": 1 if el_type == 3 else 0,
                        "expected_goals": "0.45" if el_type in (3, 4) else "0.08",
                        "expected_assists": "0.28" if el_type == 3 else "0.08",
                        "expected_goal_involvements": "0.73" if el_type in (3, 4) else "0.16",
                        "yellow_cards": 0,
                        "red_cards": 0,
                    }
                )
        (summaries_dir / f"{pid}.json").write_text(json.dumps({"history": hist}), encoding="utf-8")


def synthetic_directional_soccer_stage1_df(n_matches: int = 150) -> pl.DataFrame:
    """Create a deterministic chronological EPL Stage 1 dataset with directional 1X2 signal."""
    rng = np.random.default_rng(RANDOM_SEED)
    base_time = datetime(2024, 8, 17, 14, 0, tzinfo=UTC)

    rows = []
    for i in range(n_matches):
        day_offset = i // 2
        ts = base_time + timedelta(days=day_offset, hours=(i % 2) * 2)
        strength_diff = float(rng.uniform(-1.6, 1.6))
        elo_diff = 48.0 + 135.0 * strength_diff
        p_h_elo, p_d_elo, p_a_elo = compute_elo_1x2_probabilities(elo_diff, draw_param=0.26)

        npxgd_home = 0.55 * strength_diff
        npxgd_away = -0.55 * strength_diff
        gk_diff = 0.35 * strength_diff
        fwd_diff = 0.22 * strength_diff

        # True outcome generated from strong directional 1X2 probabilities
        p_h_true, p_d_true, p_a_true = compute_elo_1x2_probabilities(
            48.0 + 240.0 * strength_diff, draw_param=0.24
        )
        outcome_1x2 = int(rng.choice(3, p=[p_h_true, p_d_true, p_a_true]))
        if outcome_1x2 == 0:
            home_goals = max(1, int(round(1.9 + 0.6 * max(0.0, strength_diff))))
            away_goals = max(0, home_goals - int(rng.choice([1, 2])))
        elif outcome_1x2 == 1:
            draw_g = int(rng.choice([0, 1, 2], p=[0.30, 0.50, 0.20]))
            home_goals = draw_g
            away_goals = draw_g
        else:
            away_goals = max(1, int(round(1.8 + 0.6 * max(0.0, -strength_diff))))
            home_goals = max(0, away_goals - int(rng.choice([1, 2])))

        rows.append(
            {
                "sport": "soccer",
                "season": 20242025,
                "matchweek": (i // 10) + 1,
                "match_id": 202400001 + i,
                "event_id": 202400001 + i,
                "event_seq": 1,
                "start_time_utc": ts,
                "home_team": "ARS" if i % 2 == 0 else "LIV",
                "away_team": "MCI" if i % 2 == 0 else "CHE",
                "elo_home_pre": 1500.0 + 67.5 * strength_diff,
                "elo_away_pre": 1500.0 - 67.5 * strength_diff,
                "elo_diff_pre": elo_diff,
                "elo_home_win_prob": p_h_elo,
                "elo_draw_prob": p_d_elo,
                "elo_away_win_prob": p_a_elo,
                "npxgd_per_90_w10_home": npxgd_home,
                "npxgd_per_90_w10_away": npxgd_away,
                "npxgd_per_90_w10_diff": npxgd_home - npxgd_away,
                "npxgf_pct_w10_diff": float(np.clip(0.12 * strength_diff, -0.35, 0.35)),
                "pressing_intensity_diff": 1.2 * strength_diff,
                "deep_completions_per_90_w10_diff": 2.0 * strength_diff,
                "rest_advantage": 1 if strength_diff > 0 else 0,
                "gk_gsaa_per_90_diff": gk_diff,
                "fwd_npxg_per_90_diff": fwd_diff,
                "mid_xg_chain_per_90_diff": 0.20 * strength_diff,
                "home_goals": home_goals,
                "away_goals": away_goals,
                "outcome_1x2": outcome_1x2,
                "home_win": 1 if outcome_1x2 == 0 else 0,
                "is_draw": 1 if outcome_1x2 == 1 else 0,
                "away_win": 1 if outcome_1x2 == 2 else 0,
            }
        )
    return pl.DataFrame(rows)


def synthetic_soccer_stage2_df(n_matches: int = 20) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Create synthetic outfield and goalkeeper feature frames for Stage 2 testing."""
    rng = np.random.default_rng(RANDOM_SEED)
    base_time = datetime(2024, 8, 17, 14, 0, tzinfo=UTC)

    outfield_rows = []
    gk_rows = []
    for m_idx in range(n_matches):
        match_id = 2024001 + m_idx
        ts = base_time + timedelta(days=m_idx * 3)
        m_date = ts.date()

        for side_idx, (team, opp) in enumerate([("ARS", "MCI"), ("MCI", "ARS")]):
            is_home = side_idx == 0
            base_pid = 1000 if team == "ARS" else 2000

            gk_rows.append(
                {
                    "match_id": match_id,
                    "event_id": match_id,
                    "match_date": m_date,
                    "start_time_utc": ts,
                    "season": 20242025,
                    "player_id": base_pid + 1,
                    "player_name": f"{team} GK",
                    "team": team,
                    "opponent": opp,
                    "is_home": is_home,
                    "is_starter": True,
                    "minutes": 90.0,
                    "gsaa_per_90_shrunk": 0.15 if team == "ARS" else -0.05,
                    "save_pct_shrunk": 0.74 if team == "ARS" else 0.69,
                }
            )

            for p_idx, pos in enumerate(["FWD", "FWD", "MID", "MID", "DEF", "DEF"], start=2):
                is_fwd = pos == "FWD"
                outfield_rows.append(
                    {
                        "match_id": match_id,
                        "event_id": match_id,
                        "event_seq": 1,
                        "match_date": m_date,
                        "start_time_utc": ts,
                        "season": 20242025,
                        "player_id": base_pid + p_idx,
                        "player_name": f"{team}_{pos}_{p_idx}",
                        "team": team,
                        "opponent": opp,
                        "is_home": is_home,
                        "position_group": pos,
                        "is_starter": True,
                        "minutes": float(rng.uniform(70.0, 90.0)),
                        "goals": int(rng.poisson(0.45 if is_fwd else 0.12)),
                        "assists": int(rng.poisson(0.25 if pos != "DEF" else 0.08)),
                        "shots": int(rng.poisson(2.8 if is_fwd else 1.1)),
                        "sot": int(rng.poisson(1.2 if is_fwd else 0.4)),
                        "rolling_minutes": 82.0 if is_fwd else 85.0,
                        "rolling_start_rate": 0.90,
                        "availability_weight": 1.0,
                        "team_injury_vacated_minutes_pos": 0.0,
                        "rolling_npxg_per_90": 0.48 if is_fwd else 0.14,
                        "rolling_xg_per_90": 0.55 if is_fwd else 0.14,
                        "rolling_xa_per_90": 0.22 if pos != "DEF" else 0.08,
                        "rolling_xg_chain_per_90": 0.72 if is_fwd else 0.45,
                        "rolling_xg_buildup_per_90": 0.25 if is_fwd else 0.35,
                        "rolling_shots_per_90": 3.10 if is_fwd else 1.20,
                        "rolling_sot_per_90": 1.35 if is_fwd else 0.42,
                        "rolling_key_passes_per_90": 1.40 if pos != "DEF" else 0.60,
                        "rolling_goals_per_90": 0.50 if is_fwd else 0.12,
                        "rolling_assists_per_90": 0.22 if pos != "DEF" else 0.08,
                        "career_shot_conversion_shrunk": 0.16 if is_fwd else 0.09,
                        "is_penalty_taker": p_idx == 2,
                        "is_set_piece_taker": p_idx == 4,
                        "opp_xga_per_90": 1.45,
                        "opp_sot_against_per_90": 4.5,
                        "opp_ppda": 11.5,
                        "opp_gk_gsaa_per_90_shrunk": 0.0,
                        "stage1_team_win_prob": 0.45 if is_home else 0.30,
                        "stage1_draw_prob": 0.25,
                        "stage1_expected_team_goals": 1.65 if is_home else 1.25,
                        "team_rest_days": 6,
                        "is_midweek_turnaround": False,
                    }
                )

    return pl.DataFrame(outfield_rows), pl.DataFrame(gk_rows)


def synthetic_epl_dataset() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Create a multi-season + double-gameweek EPL fixture dataset for feature testing."""
    matches_df = pl.DataFrame(
        {
            "sport": ["soccer"] * 5,
            "season": [20232024, 20232024, 20242025, 20242025, 20242025],
            "matchweek": [1, 2, 1, 2, 2],
            "match_id": [2023001, 2023002, 2024001, 2024002, 2024003],
            "event_seq": [1, 1, 1, 1, 2],  # Double-gameweek sequence on 2024-08-24
            "match_date": [
                date(2023, 8, 12),
                date(2023, 8, 19),
                date(2024, 8, 17),
                date(2024, 8, 24),
                date(2024, 8, 24),
            ],
            "start_time_utc": [
                datetime(2023, 8, 12, 14, 0, tzinfo=UTC),
                datetime(2023, 8, 19, 14, 0, tzinfo=UTC),
                datetime(2024, 8, 17, 14, 0, tzinfo=UTC),
                datetime(2024, 8, 24, 11, 30, tzinfo=UTC),
                datetime(2024, 8, 24, 16, 30, tzinfo=UTC),
            ],
            "home_team": ["ARS", "MCI", "ARS", "IPS", "ARS"],
            "away_team": ["MCI", "ARS", "IPS", "ARS", "MCI"],
            "venue_timezone": ["Europe/London"] * 5,
            "game_state": ["FINAL"] * 5,
            "home_goals": [2, 1, 3, 0, 2],
            "away_goals": [1, 1, 0, 2, 1],
            "outcome_1x2": [0, 1, 0, 2, 0],
            "home_win": [1, 0, 1, 0, 1],
            "is_draw": [0, 1, 0, 0, 0],
            "away_win": [0, 0, 0, 1, 0],
        }
    )

    team_rows = []
    for row in matches_df.iter_rows(named=True):
        mid = int(row["match_id"])
        mdate = row["match_date"]
        s_utc = row["start_time_utc"]
        s_val = int(row["season"])
        ev_seq = int(row["event_seq"])
        ht = str(row["home_team"])
        at = str(row["away_team"])
        hg = int(row["home_goals"])
        ag = int(row["away_goals"])

        team_rows.append(
            {
                "match_id": mid,
                "event_seq": ev_seq,
                "match_date": mdate,
                "start_time_utc": s_utc,
                "season": s_val,
                "team": ht,
                "opponent": at,
                "is_home": True,
                "goals_for": hg,
                "goals_against": ag,
                "shots_for": 15,
                "shots_against": 10,
                "sot_for": 6,
                "sot_against": 4,
                "xgf": 1.85,
                "xga": 1.05,
                "npxgf": 1.70,
                "npxga": 1.05,
                "ppda": 9.5,
                "opp_ppda": 13.0,
                "deep_completions": 8,
                "opp_deep_completions": 4,
                "corners_for": 7,
                "corners_against": 3,
                "fouls_for": 10,
                "fouls_against": 12,
                "yellow_cards": 1,
                "red_cards": 0,
                "has_understat_xg": True,
            }
        )
        team_rows.append(
            {
                "match_id": mid,
                "event_seq": ev_seq,
                "match_date": mdate,
                "start_time_utc": s_utc,
                "season": s_val,
                "team": at,
                "opponent": ht,
                "is_home": False,
                "goals_for": ag,
                "goals_against": hg,
                "shots_for": 10,
                "shots_against": 15,
                "sot_for": 4,
                "sot_against": 6,
                "xgf": 1.05,
                "xga": 1.85,
                "npxgf": 1.05,
                "npxga": 1.70,
                "ppda": 13.0,
                "opp_ppda": 9.5,
                "deep_completions": 4,
                "opp_deep_completions": 8,
                "corners_for": 3,
                "corners_against": 7,
                "fouls_for": 12,
                "fouls_against": 10,
                "yellow_cards": 2,
                "red_cards": 0,
                "has_understat_xg": True,
            }
        )
    team_logs_df = pl.DataFrame(team_rows)

    outfield_rows = []
    gk_rows = []
    for row in matches_df.iter_rows(named=True):
        mid = int(row["match_id"])
        mdate = row["match_date"]
        s_utc = row["start_time_utc"]
        s_val = int(row["season"])
        ev_seq = int(row["event_seq"])
        ht = str(row["home_team"])
        at = str(row["away_team"])

        for side_idx, (team_code, opp_code) in enumerate([(ht, at), (at, ht)]):
            is_h = side_idx == 0
            base_pid = {"ARS": 1000, "MCI": 2000, "IPS": 3000}[team_code]
            gk_rows.append(
                {
                    "match_id": mid,
                    "event_seq": ev_seq,
                    "match_date": mdate,
                    "start_time_utc": s_utc,
                    "season": s_val,
                    "player_id": base_pid + 1,
                    "player_name": f"{team_code} GK",
                    "team": team_code,
                    "opponent": opp_code,
                    "is_home": is_h,
                    "is_starter": True,
                    "minutes": 90.0,
                    "shots_on_target_against": 4,
                    "saves": 3,
                    "goals_against": 1,
                    "clean_sheet": 0,
                    "xga_faced": 1.25,
                    "gsaa": 0.25,
                }
            )
            for pos_idx, pos_grp in enumerate(["FWD", "MID", "DEF"], start=2):
                outfield_rows.append(
                    {
                        "match_id": mid,
                        "event_seq": ev_seq,
                        "match_date": mdate,
                        "start_time_utc": s_utc,
                        "season": s_val,
                        "player_id": base_pid + pos_idx,
                        "player_name": f"{team_code} {pos_grp}",
                        "team": team_code,
                        "opponent": opp_code,
                        "is_home": is_h,
                        "position_group": pos_grp,
                        "is_starter": True,
                        "minutes": 90.0,
                        "goals": 1 if pos_grp == "FWD" else 0,
                        "assists": 1 if pos_grp == "MID" else 0,
                        "shots": 3 if pos_grp == "FWD" else 1,
                        "sot": 2 if pos_grp == "FWD" else 0,
                        "key_passes": 2 if pos_grp == "MID" else 1,
                        "xg": 0.55 if pos_grp == "FWD" else 0.15,
                        "npxg": 0.45 if pos_grp == "FWD" else 0.15,
                        "xa": 0.30 if pos_grp == "MID" else 0.10,
                        "xg_chain": 0.75,
                        "xg_buildup": 0.35,
                        "yellow_cards": 0,
                        "red_cards": 0,
                    }
                )

    outfield_logs_df = pl.DataFrame(outfield_rows)
    gk_logs_df = pl.DataFrame(gk_rows)
    return matches_df, team_logs_df, outfield_logs_df, gk_logs_df
