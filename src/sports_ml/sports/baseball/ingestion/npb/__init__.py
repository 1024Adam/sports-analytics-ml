"""Nippon Professional Baseball (NPB) ingestion package (`baseball/ingestion/npb/`)."""

from __future__ import annotations

from sports_ml.sports.baseball.ingestion.npb.client import (
    NPB_BIS_BASE_URL,
    NPB_GAME_ID_OFFSET,
    NPBClient,
    build_npb_team_logs_from_games,
    namespace_npb_game_id,
    parse_npb_boxscore_payload,
    parse_npb_calendar_html,
    parse_npb_roster_payload,
    parse_npb_schedule_payload,
    resolve_npb_sub_league_and_dh,
    resolve_npb_venue,
)
from sports_ml.sports.baseball.ingestion.npb.micro import (
    compute_npb_dips_and_tactical_micro_features,
    compute_npb_venue_park_interaction,
)

__all__ = [
    "NPBClient",
    "NPB_BIS_BASE_URL",
    "NPB_GAME_ID_OFFSET",
    "build_npb_team_logs_from_games",
    "compute_npb_dips_and_tactical_micro_features",
    "compute_npb_venue_park_interaction",
    "namespace_npb_game_id",
    "parse_npb_boxscore_payload",
    "parse_npb_calendar_html",
    "parse_npb_roster_payload",
    "parse_npb_schedule_payload",
    "resolve_npb_sub_league_and_dh",
    "resolve_npb_venue",
]
