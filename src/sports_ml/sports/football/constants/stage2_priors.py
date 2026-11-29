"""Stage 2 player-model priors (approximate NFL replacement/league levels per position)."""

from __future__ import annotations

from typing import Final

# Receiving yards per (estimated) route run priors by position; routes = snaps x team dropback rate.
YPRR_PRIORS: Final[dict[str, float]] = {"WR": 1.50, "TE": 1.20, "RB": 0.80}

# Position priors for shrunk, per-opportunity rates and role shares. Fixed constants (not
# estimated from the evaluation data) so cold-start rows never depend on future games.
POSITION_PRIORS: Final[dict[str, dict[str, float]]] = {
    "QB": {
        "pass_att_share": 0.95,
        "comp_rate": 0.645,
        "yds_per_att": 7.0,
        "td_per_att": 0.044,
        "int_per_att": 0.025,
        "rush_att_pg": 3.0,
        "rush_ypc": 5.0,
        "rush_td_per_carry": 0.035,
        "snap_share": 0.98,
    },
    "RB": {
        "carry_share": 0.30,
        "gl_carry_share": 0.30,
        "rz_carry_share": 0.30,
        "target_share": 0.08,
        "rz_target_share": 0.07,
        "air_yards_share": 0.02,
        "rush_ypc": 4.2,
        "rush_td_per_carry": 0.04,
        "catch_rate": 0.77,
        "rec_yds_per_target": 5.9,
        "rec_td_per_target": 0.025,
        "snap_share": 0.45,
    },
    "WR": {
        "target_share": 0.14,
        "rz_target_share": 0.12,
        "air_yards_share": 0.15,
        "catch_rate": 0.64,
        "rec_yds_per_target": 8.2,
        "rec_td_per_target": 0.050,
        "snap_share": 0.75,
    },
    "TE": {
        "target_share": 0.09,
        "rz_target_share": 0.10,
        "air_yards_share": 0.08,
        "catch_rate": 0.68,
        "rec_yds_per_target": 7.4,
        "rec_td_per_target": 0.060,
        "snap_share": 0.65,
    },
}
# Draft-capital bonus (pick 1 = full bonus) added to the share priors of drafted players.
DRAFT_SHARE_BONUS: Final[dict[str, dict[str, float]]] = {
    "QB": {"pass_att_share": 0.03},
    "RB": {"carry_share": 0.20, "target_share": 0.04},
    "WR": {"target_share": 0.10},
    "TE": {"target_share": 0.05},
}
STAGE2_SHRINK_K: Final[dict[str, float]] = {
    "share": 60.0,
    "yards": 40.0,
    "td": 120.0,
    "qb_att": 200.0,
    "qb_td": 250.0,
    "defense_games": 6.0,
    "team_games": 6.0,
}
