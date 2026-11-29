"""Synthetic Stage 1 / Stage 2 model-training frames for hockey tests."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl

from sports_ml.config import RANDOM_SEED


def synthetic_directional_stage1_df(n_games: int = 120) -> pl.DataFrame:
    """Create a deterministic chronological Stage 1 dataset with a clear predictive signal."""
    rng = np.random.default_rng(RANDOM_SEED)
    base_time = datetime(2024, 10, 1, 23, 0, tzinfo=UTC)

    rows = []
    for i in range(n_games):
        # 2 games per day across 60 days
        day_offset = i // 2
        ts = base_time + timedelta(days=day_offset, hours=i % 2)
        strength_diff = float(rng.uniform(-1.5, 1.5))
        elo_diff = 35.0 + 120.0 * strength_diff
        elo_prob = 1.0 / (1.0 + 10.0 ** (-elo_diff / 400.0))

        xgf_pct_home = float(np.clip(0.50 + 0.08 * strength_diff, 0.35, 0.65))
        xgf_pct_away = float(np.clip(0.50 - 0.08 * strength_diff, 0.35, 0.65))
        gsax_diff = 0.60 * strength_diff

        true_logit = 1.8 * strength_diff
        true_prob = 1.0 / (1.0 + np.exp(-true_logit))
        home_win = 1 if float(rng.uniform(0.0, 1.0)) < true_prob else 0
        home_reg_goals = max(1, int(round(3.2 + 1.1 * strength_diff)))
        away_reg_goals = max(1, int(round(2.9 - 1.0 * strength_diff)))

        rows.append(
            {
                "sport": "hockey",
                "season": 20242025,
                "game_id": 2024020001 + i,
                "event_id": 2024020001 + i,
                "event_seq": 1,
                "start_time_utc": ts,
                "home_team": "BOS" if i % 2 == 0 else "COL",
                "away_team": "TOR" if i % 2 == 0 else "MTL",
                "elo_home_pre": 1500.0 + 60.0 * strength_diff,
                "elo_away_pre": 1500.0 - 60.0 * strength_diff,
                "elo_diff_pre": elo_diff,
                "elo_home_win_prob": elo_prob,
                "xgf_pct_5v5_w10_home": xgf_pct_home,
                "xgf_pct_5v5_w10_away": xgf_pct_away,
                "xgf_pct_5v5_w10_diff": xgf_pct_home - xgf_pct_away,
                "goalie_gsax_per_60_diff": gsax_diff,
                "forward_ixg_per_60_diff": 0.25 * strength_diff,
                "st_net_edge_home_vs_away": 0.10 * strength_diff,
                "rest_advantage": 1 if strength_diff > 0 else 0,
                "home_reg_goals": home_reg_goals,
                "away_reg_goals": away_reg_goals,
                "home_goals": home_reg_goals,
                "away_goals": away_reg_goals,
                "home_win": home_win,
            }
        )
    return pl.DataFrame(rows)


def synthetic_stage2_skater_df(n_games: int = 20) -> pl.DataFrame:
    """Create a deterministic multi-game Stage 2 skater feature & target dataset."""
    rng = np.random.default_rng(RANDOM_SEED)
    base_time = datetime(2024, 10, 1, 23, 0, tzinfo=UTC)

    players = [
        (8477956, "David Pastrnak", "BOS", "F", 16.5, 3.8, 10.5, 1.5, 1.8),
        (8473419, "Brad Marchand", "BOS", "F", 15.0, 3.0, 7.5, 0.9, 1.4),
        (8479325, "Charlie McAvoy", "BOS", "D", 20.0, 2.5, 5.5, 0.35, 1.2),
        (8479318, "Auston Matthews", "TOR", "F", 17.0, 4.0, 11.5, 1.7, 1.4),
        (8478483, "Mitch Marner", "TOR", "F", 16.5, 3.5, 6.8, 0.8, 2.0),
        (8476853, "Morgan Rielly", "TOR", "D", 19.5, 2.5, 5.2, 0.30, 1.3),
    ]

    rows = []
    for g_idx in range(n_games):
        gid = 2024020100 + g_idx
        ts = base_time + timedelta(days=g_idx * 2)
        gdate = date(2024, 10, 1) + timedelta(days=g_idx * 2)
        for pid, pname, team, pos, ev_toi, pp_toi, sog_60, g_60, a_60 in players:
            opp = "TOR" if team == "BOS" else "BOS"
            tot_toi = ev_toi + pp_toi
            opp_gsax = float(rng.uniform(-0.8, 0.8))
            s1_lambda = float(rng.uniform(2.5, 3.8))

            sog = max(0, int(round(sog_60 * (tot_toi / 60.0) + rng.normal(0.0, 0.6))))
            goals = 1 if float(rng.uniform(0.0, 1.0)) < (g_60 * tot_toi / 60.0) else 0
            assists = 1 if float(rng.uniform(0.0, 1.0)) < (a_60 * tot_toi / 60.0) else 0

            rows.append(
                {
                    "game_id": gid,
                    "event_id": gid,
                    "event_seq": 1,
                    "game_date": gdate,
                    "start_time_utc": ts,
                    "season": 20242025,
                    "player_id": pid,
                    "player_name": pname,
                    "team": team,
                    "opponent": opp,
                    "position_group": pos,
                    "is_home": team == "BOS",
                    "rolling_toi_ev_min": ev_toi,
                    "rolling_toi_pp_min": pp_toi,
                    "rolling_toi_total_min": tot_toi,
                    "rolling_shifts_per_game": tot_toi * 1.25,
                    "team_injury_vacated_toi_f_or_d": 0.0,
                    "rolling_sog_per_60": sog_60,
                    "rolling_icf_per_60": sog_60 * 1.8,
                    "rolling_ixg_per_60": g_60 * 0.95,
                    "rolling_goals_per_60": g_60,
                    "rolling_assists_per_60": a_60,
                    "rolling_points_per_60": g_60 + a_60,
                    "career_shooting_pct_shrunk": 0.13 if pos == "F" else 0.055,
                    "opp_xga_per_60_5v5": 2.55,
                    "opp_sa_per_60_5v5": 30.0,
                    "opp_pk_xga_per_60": 7.5,
                    "opp_penalties_taken_per_60": 3.0,
                    "opp_goalie_gsax_per_60_shrunk": opp_gsax,
                    "stage1_team_win_prob": 0.55 if team == "BOS" else 0.45,
                    "stage1_expected_team_goals": s1_lambda,
                    "team_rest_days": 2,
                    "is_b2b": False,
                    "toi_ev_min": ev_toi,
                    "toi_pp_min": pp_toi,
                    "toi_total_min": tot_toi,
                    "sog": sog,
                    "goals": goals,
                    "assists": assists,
                    "points": goals + assists,
                }
            )
    return pl.DataFrame(rows)
