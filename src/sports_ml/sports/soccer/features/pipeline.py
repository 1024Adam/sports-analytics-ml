"""EPL Soccer feature pipeline and market-odds anti-contamination firewall (`pipeline.py`).

Enforces that no `market_*` or `*odds*` columns ever enter `STAGE1_FEATURE_COLUMNS` or
`STAGE2_FEATURE_COLUMNS`, guaranteeing the EPL models remain 100% first-principles
fundamental models while preserving `market_*` columns for evaluation-only benchmarking.
"""

from __future__ import annotations

from typing import Final

from sports_ml.core.market.market import (
    assert_zero_odds_contamination,
    filter_forbidden_market_columns,
    strip_market_columns_from_frame,
)
from sports_ml.sports.soccer.features.goalkeeper import (
    build_goalkeeper_rolling_features,
    resolve_team_starting_gk_features,
)
from sports_ml.sports.soccer.features.player import build_soccer_stage2_player_features
from sports_ml.sports.soccer.features.roster import (
    build_outfield_rolling_features,
    build_soccer_roster_strength_features,
)
from sports_ml.sports.soccer.features.team import (
    build_soccer_stage1_match_features,
    build_soccer_team_rolling_features,
)
from sports_ml.sports.soccer.models.stage1.columns import SOCCER_STAGE1_CANDIDATE_FEATURE_COLS
from sports_ml.sports.soccer.models.stage2_player import SOCCER_STAGE2_OUTFIELD_FEATURE_COLS

STAGE1_FEATURE_COLUMNS: Final[tuple[str, ...]] = filter_forbidden_market_columns(
    SOCCER_STAGE1_CANDIDATE_FEATURE_COLS
)
STAGE2_FEATURE_COLUMNS: Final[tuple[str, ...]] = filter_forbidden_market_columns(
    SOCCER_STAGE2_OUTFIELD_FEATURE_COLS
)

assert_zero_odds_contamination(STAGE1_FEATURE_COLUMNS)
assert_zero_odds_contamination(STAGE2_FEATURE_COLUMNS)

__all__ = [
    "STAGE1_FEATURE_COLUMNS",
    "STAGE2_FEATURE_COLUMNS",
    "assert_zero_odds_contamination",
    "build_goalkeeper_rolling_features",
    "build_outfield_rolling_features",
    "build_soccer_roster_strength_features",
    "build_soccer_stage1_match_features",
    "build_soccer_stage2_player_features",
    "build_soccer_team_rolling_features",
    "filter_forbidden_market_columns",
    "resolve_team_starting_gk_features",
    "strip_market_columns_from_frame",
]
