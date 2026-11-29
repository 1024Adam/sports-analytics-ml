"""Cached HTTP client for Nippon Professional Baseball (`npb_client.py`).

Fetches NPB schedules, boxscores, and active `ichi-gun` (first-team) rosters into `.json.gz`
caches. Schedule/venue helpers live in `npb_schedule.py` and boxscore/roster parsers in
`npb_boxscore.py`; their public names are re-exported here.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from sports_ml.core.data.cache import read_cached_json, write_cached_json
from sports_ml.sports.baseball.ingestion.npb_boxscore import (
    parse_npb_boxscore_payload,
    parse_npb_roster_payload,
)
from sports_ml.sports.baseball.ingestion.npb_schedule import (
    NPB_GAME_ID_OFFSET,
    build_npb_team_logs_from_games,
    namespace_npb_game_id,
    parse_npb_calendar_html,
    parse_npb_schedule_payload,
    resolve_npb_sub_league_and_dh,
    resolve_npb_venue,
)

__all__ = [
    "NPB_BIS_BASE_URL",
    "NPB_GAME_ID_OFFSET",
    "NPBClient",
    "build_npb_team_logs_from_games",
    "namespace_npb_game_id",
    "parse_npb_boxscore_payload",
    "parse_npb_calendar_html",
    "parse_npb_roster_payload",
    "parse_npb_schedule_payload",
    "resolve_npb_sub_league_and_dh",
    "resolve_npb_venue",
]

NPB_BIS_BASE_URL: Final[str] = "https://npb.jp/bis/eng"


class NPBClient:
    """Cached HTTP client for NPB schedules, 12-inning boxscores, and `ichi-gun` rosters."""

    def __init__(
        self,
        cache_dir: Path,
        *,
        base_url: str = NPB_BIS_BASE_URL,
        timeout_seconds: float = 20.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.cache_dir = cache_dir
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._transport = transport
        # Calendar pages that failed (other than 404 "not published") during the latest scrape.
        self.scrape_errors: list[str] = []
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
            return dict(data) if isinstance(data, Mapping) else {"games": data}

    def _scrape_npb_season_calendars(self, season: int) -> dict[str, Any]:
        """Scrape monthly NPB BIS calendar pages (`03`..`11`) for `season`."""
        games: list[dict[str, Any]] = []
        seen_ids: set[tuple[int, int]] = set()
        # Use English BIS for >= 2008 and Japanese BIS for earlier seasons (2005-2007)
        prefix = "https://npb.jp/bis/eng" if int(season) >= 2008 else "https://npb.jp/bis"
        with httpx.Client(
            timeout=self.timeout_seconds,
            transport=self._transport,
            follow_redirects=True,
        ) as client:
            for month in range(3, 12):
                url = f"{prefix}/{int(season)}/calendar/index_{month:02d}.html"
                try:
                    resp = client.get(url)
                    if resp.status_code != 200:
                        if resp.status_code != 404:
                            self.scrape_errors.append(f"{url} -> HTTP {resp.status_code}")
                        continue
                    parsed = parse_npb_calendar_html(resp.text, season=int(season))
                    for g in parsed:
                        key = (int(g["game_id"]), int(g["event_seq"]))
                        if key not in seen_ids:
                            seen_ids.add(key)
                            games.append(g)
                except Exception as exc:
                    self.scrape_errors.append(f"{url} -> {type(exc).__name__}: {exc}")
                    continue
        return {"games": games}

    def fetch_season_schedule(
        self,
        season: int,
        *,
        is_active_season: bool = False,
        ttl_seconds: float | None = 3600.0,
    ) -> dict[str, Any]:
        """Fetch and `.json.gz`-cache NPB season schedule."""
        self.scrape_errors = []
        cache_path = self.cache_dir / "schedules" / f"npb_schedule_{int(season)}.json.gz"
        eff_ttl = ttl_seconds if is_active_season else None
        cached = read_cached_json(cache_path, ttl_seconds=eff_ttl)
        if isinstance(cached, dict) and cached.get("games"):
            return cached

        if self._transport is not None:
            payload = self._get_json(f"{int(season)}/games/schedule.json")
            write_cached_json(cache_path, payload)
            return payload

        payload = self._scrape_npb_season_calendars(int(season))
        if payload.get("games"):
            write_cached_json(cache_path, payload)
        return payload

    def fetch_boxscore(
        self,
        game_id: int,
        *,
        is_final: bool = True,
    ) -> dict[str, Any]:
        """Fetch NPB game boxscore; permanently cached once `is_final=True`."""
        ns_id = namespace_npb_game_id(game_id)
        cache_path = self.cache_dir / "boxscores" / f"{ns_id}.json.gz"
        ttl = None if is_final else 900.0
        cached = read_cached_json(cache_path, ttl_seconds=ttl)
        if isinstance(cached, dict):
            return cached

        payload = self._get_json(f"games/boxscore/{ns_id}.json")
        write_cached_json(cache_path, payload)
        return payload

    def fetch_active_rosters(
        self,
        season: int,
        *,
        ttl_seconds: float | None = 3600.0,
    ) -> dict[str, Any]:
        """Fetch NPB active `ichi-gun` (first-team) registrations."""
        cache_path = self.cache_dir / "rosters" / f"npb_rosters_{int(season)}.json.gz"
        cached = read_cached_json(cache_path, ttl_seconds=ttl_seconds)
        if isinstance(cached, dict):
            return cached

        payload = self._get_json(f"{int(season)}/rosters/active.json")
        write_cached_json(cache_path, payload)
        return payload
