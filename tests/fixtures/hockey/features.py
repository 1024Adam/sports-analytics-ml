"""Deterministic multi-game NHL feature-pipeline datasets for hockey tests."""

from __future__ import annotations

from datetime import UTC, date, datetime

import polars as pl


def sample_hockey_datasets() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Generate deterministic multi-game NHL games, team logs, skater logs, and goalie logs."""
    games_df = pl.DataFrame(
        {
            "sport": ["hockey"] * 3,
            "season": [20242025] * 3,
            "game_type": [2, 2, 2],
            "game_id": [2024020001, 2024020002, 2024020003],
            "game_date": [date(2024, 10, 10), date(2024, 10, 12), date(2024, 10, 15)],
            "start_time_utc": [
                datetime(2024, 10, 10, 23, 0, tzinfo=UTC),
                datetime(2024, 10, 12, 23, 0, tzinfo=UTC),
                datetime(2024, 10, 15, 23, 0, tzinfo=UTC),
            ],
            "home_team": ["BOS", "TOR", "BOS"],
            "away_team": ["TOR", "BOS", "TOR"],
            "game_state": ["FINAL", "FINAL", "FINAL"],
            "finish_period_type": ["REG", "REG", "REG"],
            "home_goals": [4, 2, 5],
            "away_goals": [2, 3, 1],
            "home_reg_goals": [4, 2, 5],
            "away_reg_goals": [2, 3, 1],
            "home_win": [1, 0, 1],
        }
    )

    team_logs = pl.DataFrame(
        {
            "game_id": [2024020001, 2024020001, 2024020002, 2024020002, 2024020003, 2024020003],
            "game_date": [
                date(2024, 10, 10),
                date(2024, 10, 10),
                date(2024, 10, 12),
                date(2024, 10, 12),
                date(2024, 10, 15),
                date(2024, 10, 15),
            ],
            "start_time_utc": [
                datetime(2024, 10, 10, 23, 0, tzinfo=UTC),
                datetime(2024, 10, 10, 23, 0, tzinfo=UTC),
                datetime(2024, 10, 12, 23, 0, tzinfo=UTC),
                datetime(2024, 10, 12, 23, 0, tzinfo=UTC),
                datetime(2024, 10, 15, 23, 0, tzinfo=UTC),
                datetime(2024, 10, 15, 23, 0, tzinfo=UTC),
            ],
            "season": [20242025] * 6,
            "team": ["BOS", "TOR", "TOR", "BOS", "BOS", "TOR"],
            "opponent": ["TOR", "BOS", "BOS", "TOR", "TOR", "BOS"],
            "is_home": [True, False, True, False, True, False],
            "goals_for": [4, 2, 2, 3, 5, 1],
            "goals_against": [2, 4, 3, 2, 1, 5],
            "sog_for": [34, 26, 28, 32, 36, 25],
            "sog_against": [26, 34, 32, 28, 25, 36],
            "xgf_5v5": [2.9, 1.8, 2.0, 2.6, 3.3, 1.5],
            "xga_5v5": [1.8, 2.9, 2.6, 2.0, 1.5, 3.3],
            "cf_5v5": [58, 42, 46, 54, 62, 40],
            "ca_5v5": [42, 58, 54, 46, 40, 62],
            "ff_5v5": [44, 31, 35, 41, 47, 30],
            "fa_5v5": [31, 44, 41, 35, 30, 47],
            "hd_xgf_5v5": [1.3, 0.7, 0.8, 1.1, 1.5, 0.6],
            "hd_xga_5v5": [0.7, 1.3, 1.1, 0.8, 0.6, 1.5],
            "toi_5v5_minutes": [49.0, 49.0, 50.0, 50.0, 48.0, 48.0],
            "pp_goals": [1.0, 0.0, 0.0, 1.0, 2.0, 0.0],
            "pp_opportunities": [3.0, 3.0, 2.0, 3.0, 4.0, 3.0],
            "pp_xgf": [0.8, 0.4, 0.3, 0.7, 1.1, 0.4],
            "pp_toi_min": [5.0, 5.0, 4.0, 5.0, 6.0, 5.0],
            "pk_goals_against": [0.0, 1.0, 1.0, 0.0, 0.0, 2.0],
            "pk_times_shorthanded": [3.0, 3.0, 3.0, 2.0, 3.0, 4.0],
            "pk_xga": [0.4, 0.8, 0.7, 0.3, 0.4, 1.1],
            "pk_toi_min": [5.0, 5.0, 5.0, 4.0, 5.0, 6.0],
        }
    )

    skater_rows = []
    # 2 forwards + 1 defenseman per team per game
    players_spec = [
        (8477956, "David Pastrnak", "BOS", "F", 21.0, 17.0, 4.0, 2, 1, 6, 0.85, 2.4),
        (8473419, "Brad Marchand", "BOS", "F", 18.0, 15.0, 3.0, 1, 1, 3, 0.40, 1.3),
        (8479325, "Charlie McAvoy", "BOS", "D", 24.0, 20.0, 2.0, 0, 2, 3, 0.25, 1.6),
        (8479318, "Auston Matthews", "TOR", "F", 21.0, 17.0, 4.0, 1, 0, 5, 0.70, 1.5),
        (8478483, "Mitch Marner", "TOR", "F", 20.0, 16.0, 3.0, 0, 1, 2, 0.30, 1.0),
        (8476853, "Morgan Rielly", "TOR", "D", 23.0, 19.0, 2.5, 0, 1, 2, 0.20, 0.9),
    ]
    for g_row in games_df.iter_rows(named=True):
        gid = g_row["game_id"]
        gdate = g_row["game_date"]
        gtime = g_row["start_time_utc"]
        home_t = g_row["home_team"]
        away_t = g_row["away_team"]
        for pid, pname, team, pos, toi_tot, toi_ev, toi_pp, g, a, sog, ixg, gs in players_spec:
            opp = away_t if team == home_t else home_t
            skater_rows.append(
                {
                    "game_id": gid,
                    "game_date": gdate,
                    "start_time_utc": gtime,
                    "season": 20242025,
                    "player_id": pid,
                    "player_name": pname,
                    "team": team,
                    "opponent": opp,
                    "is_home": team == home_t,
                    "position_group": pos,
                    "toi_total_min": toi_tot,
                    "toi_ev_min": toi_ev,
                    "toi_pp_min": toi_pp,
                    "toi_pk_min": max(0.0, toi_tot - toi_ev - toi_pp),
                    "goals": g,
                    "assists": a,
                    "points": g + a,
                    "sog": sog,
                    "ixg_all": ixg,
                    "ixg_5v5": ixg * 0.7,
                    "icf_all": float(sog + 2),
                    "on_ice_xgf_5v5": 1.1 if team == "BOS" else 0.7,
                    "on_ice_xga_5v5": 0.7 if team == "BOS" else 1.1,
                    "game_score": gs,
                }
            )
    skater_logs = pl.DataFrame(skater_rows)

    goalie_logs = pl.DataFrame(
        {
            "game_id": [2024020001, 2024020001, 2024020002, 2024020002, 2024020003, 2024020003],
            "game_date": [
                date(2024, 10, 10),
                date(2024, 10, 10),
                date(2024, 10, 12),
                date(2024, 10, 12),
                date(2024, 10, 15),
                date(2024, 10, 15),
            ],
            "start_time_utc": [
                datetime(2024, 10, 10, 23, 0, tzinfo=UTC),
                datetime(2024, 10, 10, 23, 0, tzinfo=UTC),
                datetime(2024, 10, 12, 23, 0, tzinfo=UTC),
                datetime(2024, 10, 12, 23, 0, tzinfo=UTC),
                datetime(2024, 10, 15, 23, 0, tzinfo=UTC),
                datetime(2024, 10, 15, 23, 0, tzinfo=UTC),
            ],
            "season": [20242025] * 6,
            "player_id": [8480280, 8479361, 8479361, 8480280, 8480280, 8479361],
            "team": ["BOS", "TOR", "TOR", "BOS", "BOS", "TOR"],
            "opponent": ["TOR", "BOS", "BOS", "TOR", "TOR", "BOS"],
            "is_home": [True, False, True, False, True, False],
            "is_starter": [True] * 6,
            "toi_min": [60.0] * 6,
            "shots_against": [26, 34, 32, 28, 25, 36],
            "saves": [24, 30, 29, 26, 24, 31],
            "goals_against": [2, 4, 3, 2, 1, 5],
            "xga_all": [2.6, 3.2, 2.9, 2.5, 2.2, 3.6],
            "gsax": [0.6, -0.8, -0.1, 0.5, 1.2, -1.4],
        }
    )
    return games_df, team_logs, skater_logs, goalie_logs
