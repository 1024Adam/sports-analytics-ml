"""Directional synthetic football Stage 1 Gold matrix."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from sports_ml.config import RANDOM_SEED

WEEK_SIZES = [15] * 18 + [6, 4, 2, 1]
PLAYOFF_TYPES = ["REG"] * 18 + ["WC", "DIV", "CON", "SB"]


def sigmoid(x: np.ndarray) -> np.ndarray:
    return np.asarray(1.0 / (1.0 + np.exp(-x)), dtype=np.float64)


def synthetic_gold(n_seasons: int = 8, *, seed: int = RANDOM_SEED) -> pl.DataFrame:
    """Directional synthetic Gold matrix: noisy views of a latent strength gap drive outcomes."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    for si in range(n_seasons):
        season = 2012 + si
        base = datetime(season, 9, 8, 17, 0, tzinfo=UTC)
        gid = 0
        for wi, (n_games, stype) in enumerate(zip(WEEK_SIZES, PLAYOFF_TYPES, strict=True)):
            week = wi + 1
            for g in range(n_games):
                gid += 1
                neutral = stype == "SB"
                d = float(rng.normal())
                hfa = 0.0 if neutral else 2.0
                margin = hfa + 6.5 * d + float(rng.normal(0.0, 13.5))
                hs = max(0, round(22.0 + margin / 2.0 + float(rng.normal(0.0, 5.0))))
                as_ = max(0, round(22.0 - margin / 2.0 + float(rng.normal(0.0, 5.0))))
                tie = hs == as_
                elo_diff = 30.0 * d + float(rng.normal(0.0, 90.0))
                hfa_elo = 0.0 if neutral else 48.0
                qb_diff = elo_diff + float(rng.normal(0.0, 25.0))
                rows.append(
                    {
                        "game_id": season * 10_000 + week * 100 + g,
                        "event_seq": 1,
                        "league": "NFL",
                        "season": season,
                        "season_type": stype,
                        "week": week,
                        "start_time_utc": base + timedelta(days=7 * wi, hours=g % 4),
                        "home_team": "KC",
                        "away_team": "BUF",
                        "game_state": "FINAL",
                        "home_score": hs,
                        "away_score": as_,
                        "home_win": None if tie else int(hs > as_),
                        "is_tie": int(tie),
                        "is_neutral_site": int(neutral),
                        "diff_elo_pre": elo_diff,
                        "qb_elo_diff_pre": qb_diff + hfa_elo,
                        "elo_home_win_prob": float(sigmoid(np.array((elo_diff + hfa_elo) / 173.7))),
                        "qb_elo_home_win_prob": float(
                            sigmoid(np.array((qb_diff + hfa_elo) / 173.7))
                        ),
                        "diff_off_epa_per_play_std": 0.06 * d + float(rng.normal(0.0, 0.06)),
                        "diff_def_epa_per_play_std": -0.05 * d + float(rng.normal(0.0, 0.06)),
                        "diff_adj_epa_net": 0.08 * d + float(rng.normal(0.0, 0.07)),
                        "diff_qb_value": 0.05 * d + float(rng.normal(0.0, 0.05)),
                        "diff_qb_epa_per_dropback": 0.05 * d + float(rng.normal(0.0, 0.05)),
                        "home_qb_value": 0.02 + 0.02 * d,
                        "away_qb_value": 0.02 - 0.02 * d,
                        "home_days_rest": 7.0,
                        "away_days_rest": 7.0,
                        "is_playoff": int(stype != "REG"),
                    }
                )
    return pl.DataFrame(rows).with_columns(
        pl.col("season").cast(pl.Int32), pl.col("week").cast(pl.Int16)
    )
