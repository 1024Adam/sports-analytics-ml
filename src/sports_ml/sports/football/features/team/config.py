"""Team-feature configuration: tunable constants, metric registry, and column naming.

Data-only leaf of `features/team/team.py` (the `team` package re-exports every public name here).
Every feature built from these definitions uses only the team's *previous* games; see
`features/team/team.py`.
"""

from __future__ import annotations

from typing import Final, NamedTuple

from pydantic import BaseModel, ConfigDict

K_TEAM_GAMES: Final[float] = 8.0
EWMA_ALPHA: Final[float] = 0.30
ROLLING_WINDOWS: Final[tuple[int, ...]] = (4, 8)
PRIOR_WEIGHT_MIN: Final[float] = 0.35
PRIOR_WEIGHT_MAX: Final[float] = 0.85
DEFAULT_ROSTER_CONTINUITY: Final[float] = 0.60
COACH_CHANGE_PRIOR_MULTIPLIER: Final[float] = 0.85
PYTHAGOREAN_EXPONENT: Final[float] = 2.37
FUMBLE_LOSS_RATE: Final[float] = 0.50
ONE_SCORE_MARGIN: Final[int] = 8
TURNOVER_DIFF_K: Final[float] = 16.0
CLOSE_GAME_K: Final[float] = 4.0
RED_ZONE_K_DRIVES: Final[float] = 20.0
LEAGUE_RED_ZONE_TD_RATE: Final[float] = 0.57
RIDGE_PLAYS_SCALE: Final[float] = 50.0
CONTINUITY_CUTOFF_MINUTES: Final[int] = 90
STARTER_DEPTH_RANK_MAX: Final[int] = 2


class TeamMetric(NamedTuple):
    """An exposure-normalized team metric `sum(num) / sum(den)` and its league default."""

    name: str
    num: str
    den: str
    default: float
    defensive: bool = True


TEAM_METRICS: Final[tuple[TeamMetric, ...]] = (
    TeamMetric("epa_per_play", "f_off_epa", "f_off_plays", 0.0),
    TeamMetric("pass_epa_per_dropback", "f_off_pass_epa", "f_off_dropbacks", 0.0),
    TeamMetric("rush_epa_per_rush", "f_off_rush_epa", "f_off_rushes", -0.07),
    TeamMetric("success_rate", "f_off_success", "f_off_plays", 0.45),
    TeamMetric("early_down_success_rate", "f_off_early_success", "f_off_early_plays", 0.46),
    TeamMetric("explosive_play_rate", "f_off_explosive", "f_off_plays", 0.09),
    TeamMetric("sack_rate", "off_sacks_taken", "off_dropbacks", 0.07),
    TeamMetric("turnover_rate", "off_turnovers", "off_plays", 0.017),
    TeamMetric("points_per_drive", "f_off_drive_points", "f_off_drives", 1.95),
    TeamMetric("penalty_yards_per_game", "penalty_yards", "_one", 50.0, defensive=False),
)

VARIANTS: Final[tuple[str, ...]] = ("std", *(f"roll{w}" for w in ROLLING_WINDOWS), "ewma")


class TeamFeatureConfig(BaseModel):
    """Tunable cold-start and rolling parameters (defaults match the module constants)."""

    model_config = ConfigDict(frozen=True)

    k_team_games: float = K_TEAM_GAMES
    ewma_alpha: float = EWMA_ALPHA
    rolling_windows: tuple[int, ...] = ROLLING_WINDOWS
    prior_weight_min: float = PRIOR_WEIGHT_MIN
    prior_weight_max: float = PRIOR_WEIGHT_MAX
    ridge_lambda: float = K_TEAM_GAMES


def metric_sides(metric: TeamMetric) -> tuple[str, ...]:
    """Return `('off', 'def')` for two-sided metrics and `('off',)` otherwise."""
    return ("off", "def") if metric.defensive else ("off",)


def team_feature_column_names() -> tuple[str, ...]:
    """Return the ordered per-team feature column names produced by the builder."""
    cols: list[str] = []
    for metric in TEAM_METRICS:
        for side in metric_sides(metric):
            cols.extend(f"{side}_{metric.name}_{variant}" for variant in VARIANTS)
    cols.extend(
        [
            "adj_off_epa",
            "adj_def_epa",
            "adj_epa_net",
            "turnover_diff_pg",
            "turnover_regression_signal",
            "fumble_luck_pg",
            "close_game_win_pct",
            "pythag_win_pct",
            "pythag_luck",
            "rz_td_rate",
            "games_played_pre",
            "roster_continuity",
            "prior_season_weight",
        ]
    )
    return tuple(cols)


def prior_season_weight_from_continuity(
    continuity: float,
    *,
    coach_changed: bool = False,
    config: TeamFeatureConfig | None = None,
) -> float:
    """Map roster continuity `[0, 1]` (and a head-coach change) to the prior-season weight."""
    cfg = config or TeamFeatureConfig()
    c = min(max(float(continuity), 0.0), 1.0)
    weight = cfg.prior_weight_min + (cfg.prior_weight_max - cfg.prior_weight_min) * c
    return weight * (COACH_CHANGE_PRIOR_MULTIPLIER if coach_changed else 1.0)
