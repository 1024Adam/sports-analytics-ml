"""Cached HTTP client and parsers for Official MLB StatsAPI (`baseball/ingestion/mlb/api.py`).

Fetches schedules (with doubleheader `gameNumber`, probable pitchers, lineups, and venues),
game boxscores, and active 26-man / IL rosters into `.json.gz` disk caches. The schedule and
boxscore parsers live in `schedule.py` / `boxscore.py` and are re-exported here.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Final

import httpx
import polars as pl
from tenacity import retry, stop_after_attempt, wait_exponential

from sports_ml.core.data.cache import read_cached_json, write_cached_json
from sports_ml.sports.baseball.constants import (
    get_baseball_club_metadata,
    normalize_baseball_team,
)
from sports_ml.sports.baseball.ingestion.mlb.boxscore import (
    _map_position_group,
    parse_mlb_boxscore_payload,
)
from sports_ml.sports.baseball.ingestion.mlb.schedule import (
    parse_mlb_schedule_payload,
    parse_mlb_schedule_team_logs,
)

__all__ = [
    "MLB_STATSAPI_BASE_URL",
    "MLBStatsAPIClient",
    "derive_active_baseball_season",
    "parse_mlb_boxscore_payload",
    "parse_mlb_roster_payload",
    "parse_mlb_schedule_payload",
    "parse_mlb_schedule_team_logs",
]

MLB_STATSAPI_BASE_URL: Final[str] = "https://statsapi.mlb.com/api/v1"


def derive_active_baseball_season(ref_date: date | None = None) -> int:
    """Return the active 4-digit baseball calendar season year (e.g., `2026`)."""
    today = ref_date or datetime.now(tz=UTC).date()
    return int(today.year)


def parse_mlb_roster_payload(
    payload: Mapping[str, Any],
    *,
    team: str,
) -> pl.DataFrame:
    """Parse MLB StatsAPI `/api/v1/teams/{teamId}/roster` payload into a normalized roster frame."""
    norm_team = normalize_baseball_team(team)
    roster_list = payload.get("roster") or []
    rows: list[dict[str, Any]] = []
    for entry in roster_list:
        if not isinstance(entry, Mapping):
            continue
        person = entry.get("person") or {}
        if not isinstance(person, Mapping) or person.get("id") is None:
            continue
        pid = int(person["id"])
        pname = str(person.get("fullName") or f"Player {pid}")
        pos_node = entry.get("position") or person.get("primaryPosition") or {}
        pos_abbrev = (
            str(pos_node.get("abbreviation") or "DH").upper()
            if isinstance(pos_node, Mapping)
            else "DH"
        )
        bat_node = person.get("batSide") or entry.get("batSide") or {}
        pitch_node = person.get("pitchHand") or entry.get("pitchHand") or {}
        bat_side = (
            str(bat_node.get("code") or "R").upper()
            if isinstance(bat_node, Mapping)
            else str(bat_node or "R").upper()
        )
        pitch_hand = (
            str(pitch_node.get("code") or "R").upper()
            if isinstance(pitch_node, Mapping)
            else str(pitch_node or "R").upper()
        )
        status_node = entry.get("status") or {}
        status_code = (
            str(status_node.get("code") or "A").upper()
            if isinstance(status_node, Mapping)
            else str(status_node or "A").upper()
        )
        is_available = status_code in {"A", "ACT", "ACTIVE"}
        is_pitcher = pos_abbrev in {"P", "SP", "RP", "CL", "TWP"}

        rows.append(
            {
                "player_id": pid,
                "player_name": pname,
                "team": norm_team,
                "league": "MLB",
                "position_group": "P" if is_pitcher else _map_position_group(pos_abbrev),
                "is_pitcher": is_pitcher,
                "bat_side": bat_side if bat_side in {"L", "R", "S"} else "R",
                "pitch_hand": pitch_hand if pitch_hand in {"L", "R"} else "R",
                "status_code": status_code,
                "is_available": is_available,
            }
        )
    if not rows:
        return pl.DataFrame(
            schema={
                "player_id": pl.Int64,
                "player_name": pl.Utf8,
                "team": pl.Utf8,
                "league": pl.Utf8,
                "position_group": pl.Utf8,
                "is_pitcher": pl.Boolean,
                "bat_side": pl.Utf8,
                "pitch_hand": pl.Utf8,
                "status_code": pl.Utf8,
                "is_available": pl.Boolean,
            }
        )
    return pl.DataFrame(rows)


class MLBStatsAPIClient:
    """Cached HTTP client for Official MLB StatsAPI (`statsapi.mlb.com/api/v1`)."""

    def __init__(
        self,
        cache_dir: Path,
        *,
        base_url: str = MLB_STATSAPI_BASE_URL,
        timeout_seconds: float = 20.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.cache_dir = cache_dir
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._transport = transport
        (self.cache_dir / "schedules").mkdir(parents=True, exist_ok=True)
        (self.cache_dir / "boxscores").mkdir(parents=True, exist_ok=True)
        (self.cache_dir / "rosters").mkdir(parents=True, exist_ok=True)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.5, min=0.5, max=4.0),
        reraise=True,
    )
    def _get_json(self, path: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.base_url}/{path.lstrip('/')}"
        with httpx.Client(timeout=self.timeout_seconds, transport=self._transport) as client:
            resp = client.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()
            return dict(data) if isinstance(data, Mapping) else {}

    def fetch_schedule(
        self,
        start_date: date,
        end_date: date,
        *,
        ttl_seconds: float | None = 3600.0,
    ) -> dict[str, Any]:
        """Fetch MLB schedule with probable pitchers, lineups, and venue hydration."""
        cache_path = (
            self.cache_dir
            / "schedules"
            / f"schedule_{start_date.isoformat()}_{end_date.isoformat()}.json.gz"
        )
        cached = read_cached_json(cache_path, ttl_seconds=ttl_seconds)
        if isinstance(cached, dict):
            return cached

        payload = self._get_json(
            "schedule",
            params={
                "sportId": 1,
                "startDate": start_date.isoformat(),
                "endDate": end_date.isoformat(),
                "hydrate": "probablePitcher,lineups,team,venue,linescore",
            },
        )
        write_cached_json(cache_path, payload)
        return payload

    def fetch_schedule_live(self, start_date: date, end_date: date) -> dict[str, Any]:
        """Fetch a date range's games and states without reading or writing the schedule cache."""
        return self._get_json(
            "schedule",
            params={
                "sportId": 1,
                "startDate": start_date.isoformat(),
                "endDate": end_date.isoformat(),
                "hydrate": "team,venue",
            },
        )

    def fetch_season_schedule(
        self,
        season: int,
        *,
        is_active_season: bool = False,
        ttl_seconds: float | None = 3600.0,
    ) -> dict[str, Any]:
        """Fetch an entire MLB season schedule (with linescore & probablePitcher hydration)."""
        cache_path = self.cache_dir / "schedules" / f"mlb_season_{int(season)}.json.gz"
        eff_ttl = ttl_seconds if is_active_season else None
        cached = read_cached_json(cache_path, ttl_seconds=eff_ttl)
        if isinstance(cached, dict) and cached.get("dates"):
            return cached

        payload = self._get_json(
            "schedule",
            params={
                "sportId": 1,
                "season": int(season),
                "gameType": "R",
                "hydrate": "probablePitcher,team,venue,linescore",
            },
        )
        if payload.get("dates"):
            write_cached_json(cache_path, payload)
        return payload

    def fetch_boxscore(
        self,
        game_id: int,
        *,
        is_final: bool = True,
    ) -> dict[str, Any]:
        """Fetch MLB game boxscore; permanently cached once `is_final=True`."""
        cache_path = self.cache_dir / "boxscores" / f"{int(game_id)}.json.gz"
        ttl = None if is_final else 900.0
        cached = read_cached_json(cache_path, ttl_seconds=ttl)
        if isinstance(cached, dict):
            return cached

        payload = self._get_json(f"game/{int(game_id)}/boxscore")
        write_cached_json(cache_path, payload)
        return payload

    def fetch_team_roster(
        self,
        team: str,
        *,
        ttl_seconds: float | None = 3600.0,
    ) -> dict[str, Any]:
        """Fetch active MLB team roster (including status codes) from `/teams/{id}/roster`."""
        norm_team = normalize_baseball_team(team)
        club = get_baseball_club_metadata(norm_team)
        team_id = club.mlb_statsapi_id if (club and club.mlb_statsapi_id) else 119
        cache_path = self.cache_dir / "rosters" / f"{norm_team}_active.json.gz"
        cached = read_cached_json(cache_path, ttl_seconds=ttl_seconds)
        if isinstance(cached, dict):
            return cached

        payload = self._get_json(
            f"teams/{team_id}/roster",
            params={"rosterType": "fullSeason"},
        )
        write_cached_json(cache_path, payload)
        return payload
