"""Official NHL Web API (`https://api-web.nhle.com/v1/`) client (`ingestion/nhl_api.py`).

Provides deterministic disk caching (`data/raw/nhl_api/`) and `tenacity` retry/backoff
for schedules, boxscores, landing pages, and team rosters.
Supports permanent caching for `FINAL`/`OFF` games and incremental delta fetching
(`--current-season` / `--start-date` / `--end-date`).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import httpx
import polars as pl
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from sports_ml.core.data.cache import read_cached_json, write_cached_json
from sports_ml.core.data.concurrency import ExecutionBudget, active_budget, provider_slot
from sports_ml.core.data.http import retry_after_wait
from sports_ml.core.market.market import american_to_decimal, devig_probabilities
from sports_ml.sports.hockey.constants import (
    SILVER_GAMES_SCHEMA,
    get_arena_metadata,
    normalize_tricode,
)
from sports_ml.sports.hockey.ingestion.nhl_boxscore import (
    compute_single_game_score,
    parse_boxscore_payload,
    parse_toi_minutes,
)

__all__ = [
    "FINAL_GAME_STATES",
    "NHL_WEB_API_BASE_URL",
    "NHLWebAPIClient",
    "compute_single_game_score",
    "derive_active_nhl_season",
    "parse_boxscore_payload",
    "parse_roster_payload",
    "parse_schedule_payload",
    "parse_toi_minutes",
]

NHL_WEB_API_BASE_URL: Final[str] = "https://api-web.nhle.com/v1"
FINAL_GAME_STATES: Final[frozenset[str]] = frozenset({"FINAL", "OFF"})


def derive_active_nhl_season(ref_date: date | None = None) -> int:
    """Derive 8-digit NHL season ID (e.g., `20262027`) from a calendar date."""
    target = ref_date or datetime.now(tz=UTC).date()
    start_year = target.year if target.month >= 8 else target.year - 1
    return int(f"{start_year}{start_year + 1}")


def _extract_embedded_nhl_schedule_odds(
    home_obj: dict[str, Any],
    away_obj: dict[str, Any],
) -> tuple[float | None, float | None, float | None, float | None, float | None]:
    """Extract embedded partner moneylines from `homeTeam.odds` and `awayTeam.odds` if present."""
    h_odds_raw = home_obj.get("odds")
    a_odds_raw = away_obj.get("odds")
    if not isinstance(h_odds_raw, list) or not isinstance(a_odds_raw, list):
        return (None, None, None, None, None)

    def _to_dec(raw_v: Any) -> float | None:
        if raw_v is None:
            return None
        s = str(raw_v).strip().replace("+", "")
        if not s:
            return None
        try:
            v = float(s)
        except ValueError:
            return None
        if abs(v) >= 100.0:
            return float(american_to_decimal(v))
        return v if v > 1.0 else None

    h_by_prov = {
        int(item["providerId"]): _to_dec(item.get("value"))
        for item in h_odds_raw
        if isinstance(item, dict) and "providerId" in item
    }
    a_by_prov = {
        int(item["providerId"]): _to_dec(item.get("value"))
        for item in a_odds_raw
        if isinstance(item, dict) and "providerId" in item
    }
    paired_h: list[float] = []
    paired_a: list[float] = []
    for prov_id, hd in h_by_prov.items():
        ad = a_by_prov.get(prov_id)
        if hd is not None and ad is not None:
            # Exclude 3-way regulation lines where both sides are > 2.05 (overround < 0.90)
            inv_sum = (1.0 / hd) + (1.0 / ad)
            if 0.98 <= inv_sum <= 1.15:
                paired_h.append(hd)
                paired_a.append(ad)

    if not paired_h or not paired_a:
        return (None, None, None, None, None)

    mean_h = float(sum(paired_h) / len(paired_h))
    mean_a = float(sum(paired_a) / len(paired_a))
    devigged = devig_probabilities([mean_h, mean_a], method="power")
    overround = (1.0 / mean_h) + (1.0 / mean_a) - 1.0
    return (mean_h, mean_a, float(devigged[0]), float(devigged[1]), float(overround))


def parse_schedule_payload(
    payload: dict[str, Any],
    *,
    allowed_game_types: Sequence[int] = (2, 3),
) -> pl.DataFrame:
    """Parse an NHL Web API `/v1/schedule/{date}` or club-schedule payload into games."""
    rows: list[dict[str, Any]] = []
    allowed_set = set(allowed_game_types)

    game_entries: list[tuple[str | None, dict[str, Any]]] = []
    if "gameWeek" in payload and isinstance(payload["gameWeek"], list):
        for day_block in payload["gameWeek"]:
            day_str = day_block.get("date")
            for game in day_block.get("games", []):
                game_entries.append((day_str, game))
    elif "games" in payload and isinstance(payload["games"], list):
        for game in payload["games"]:
            game_entries.append((game.get("gameDate"), game))

    for day_str, game in game_entries:
        game_type = int(game.get("gameType", 2))
        if game_type not in allowed_set:
            continue

        game_id = int(game["id"])
        season = int(game.get("season") or f"{str(game_id)[:4]}{int(str(game_id)[:4]) + 1}")
        start_str = str(game.get("startTimeUTC") or f"{day_str}T23:00:00Z")
        start_utc = datetime.fromisoformat(start_str.replace("Z", "+00:00")).astimezone(UTC)
        game_date_val = date.fromisoformat(str(day_str)) if day_str else start_utc.date()

        home_obj = game.get("homeTeam", {})
        away_obj = game.get("awayTeam", {})
        home_team = normalize_tricode(str(home_obj.get("abbrev", "")))
        away_team = normalize_tricode(str(away_obj.get("abbrev", "")))

        arena_meta = get_arena_metadata(home_team)
        venue_tz = str(
            game.get("venueTimezone")
            or (arena_meta.timezone if arena_meta is not None else "America/New_York")
        )

        raw_state = str(game.get("gameState", "FUT")).upper()
        is_completed = raw_state in FINAL_GAME_STATES
        canonical_state = "FINAL" if is_completed else "FUT"

        outcome = game.get("gameOutcome") or {}
        period_desc = game.get("periodDescriptor") or {}
        raw_period_type = outcome.get("lastPeriodType") or period_desc.get("periodType")
        finish_period_type = (
            str(raw_period_type).upper() if (is_completed and raw_period_type) else None
        )

        home_score_raw = home_obj.get("score")
        away_score_raw = away_obj.get("score")

        if is_completed and home_score_raw is not None and away_score_raw is not None:
            home_goals = int(home_score_raw)
            away_goals = int(away_score_raw)
            home_win = 1 if home_goals > away_goals else 0
            if finish_period_type == "SO":
                home_reg_goals = home_goals - (1 if home_win == 1 else 0)
                away_reg_goals = away_goals - (1 if home_win == 0 else 0)
            else:
                home_reg_goals = home_goals
                away_reg_goals = away_goals
        else:
            home_goals = None
            away_goals = None
            home_reg_goals = None
            away_reg_goals = None
            home_win = None

        (
            mkt_h_dec,
            mkt_a_dec,
            mkt_p_home,
            mkt_p_away,
            mkt_overround,
        ) = _extract_embedded_nhl_schedule_odds(home_obj, away_obj)

        rows.append(
            {
                "sport": "hockey",
                "season": season,
                "game_type": game_type,
                "game_id": game_id,
                "game_date": game_date_val,
                "start_time_utc": start_utc,
                "home_team": home_team,
                "away_team": away_team,
                "venue_timezone": venue_tz,
                "game_state": canonical_state,
                "finish_period_type": finish_period_type,
                "home_goals": home_goals,
                "away_goals": away_goals,
                "home_reg_goals": home_reg_goals,
                "away_reg_goals": away_reg_goals,
                "home_win": home_win,
                "market_home_decimal_odds": mkt_h_dec,
                "market_away_decimal_odds": mkt_a_dec,
                "market_prob_home": mkt_p_home,
                "market_prob_away": mkt_p_away,
                "market_overround": mkt_overround,
            }
        )

    if not rows:
        return pl.DataFrame(schema=SILVER_GAMES_SCHEMA)

    df = pl.DataFrame(rows, schema=SILVER_GAMES_SCHEMA)
    return df.unique(subset=["game_id"], keep="last").sort(
        ["game_date", "start_time_utc", "game_id"]
    )


def parse_roster_payload(team_tricode: str, roster_payload: dict[str, Any]) -> pl.DataFrame:
    """Parse `/v1/roster/{TEAM}/current` JSON into a normalized active roster DataFrame."""
    team_code = normalize_tricode(team_tricode)
    rows: list[dict[str, Any]] = []

    groups = (
        ("forwards", "F"),
        ("defensemen", "D"),
        ("goalies", "G"),
    )
    for key_name, pos_group in groups:
        for player in roster_payload.get(key_name, []):
            player_id = int(player["id"])
            first_obj = player.get("firstName", {})
            last_obj = player.get("lastName", {})
            first_name = (
                str(first_obj.get("default", "")) if isinstance(first_obj, dict) else str(first_obj)
            )
            last_name = (
                str(last_obj.get("default", "")) if isinstance(last_obj, dict) else str(last_obj)
            )
            full_name = f"{first_name} {last_name}".strip()
            pos_code = str(player.get("positionCode", pos_group))

            rows.append(
                {
                    "team": team_code,
                    "player_id": player_id,
                    "player_name": full_name,
                    "position_code": pos_code,
                    "position_group": pos_group,
                }
            )

    schema = {
        "team": pl.Utf8(),
        "player_id": pl.Int64(),
        "player_name": pl.Utf8(),
        "position_code": pl.Utf8(),
        "position_group": pl.Utf8(),
    }
    if not rows:
        return pl.DataFrame(schema=schema)
    return pl.DataFrame(rows, schema=schema).unique(subset=["player_id"], keep="last")


class NHLWebAPIClient:
    """Cached HTTP client for the Official NHL Web API (`https://api-web.nhle.com/v1`)."""

    def __init__(
        self,
        cache_dir: Path,
        base_url: str = NHL_WEB_API_BASE_URL,
        timeout_seconds: float = 20.0,
        transport: httpx.BaseTransport | None = None,
        budget: ExecutionBudget | None = None,
    ) -> None:
        if "statsapi.web.nhl.com" in base_url:
            raise ValueError(
                "Deprecated NHL API 'statsapi.web.nhl.com' is shut down; "
                "use 'https://api-web.nhle.com/v1'."
            )
        self.cache_dir = cache_dir
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.transport = transport
        self.budget = budget

        for sub in ("schedules", "boxscores", "landings", "rosters"):
            (self.cache_dir / sub).mkdir(parents=True, exist_ok=True)

    @retry(
        retry=retry_if_exception_type((httpx.TransportError, httpx.HTTPStatusError)),
        wait=retry_after_wait(wait_exponential(multiplier=0.5, min=0.5, max=8.0)),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    def _get_json(self, endpoint: str) -> dict[str, Any]:
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        # The slot covers one attempt only, never the backoff sleep between retries.
        with (
            provider_slot(self.budget or active_budget(), "nhl"),
            httpx.Client(
                timeout=self.timeout_seconds,
                follow_redirects=True,
                transport=self.transport,
            ) as client,
        ):
            response = client.get(url)
            response.raise_for_status()
            data: dict[str, Any] = response.json()
            return data

    @staticmethod
    def _is_schedule_week_all_final(payload: dict[str, Any]) -> bool:
        game_week = payload.get("gameWeek", [])
        if not game_week:
            return False
        states: list[str] = []
        for day_block in game_week:
            for g in day_block.get("games", []):
                states.append(str(g.get("gameState", "FUT")).upper())
        return bool(states) and all(st in FINAL_GAME_STATES for st in states)

    def fetch_schedule_now(self, *, ttl_seconds: float = 900.0) -> dict[str, Any]:
        """Fetch `/v1/schedule/now` for active season detection and today's slate."""
        cache_path = self.cache_dir / "schedules" / "schedule_now.json.gz"
        cached = read_cached_json(cache_path, ttl_seconds=ttl_seconds)
        if isinstance(cached, dict):
            return cached

        payload = self._get_json("/schedule/now")
        write_cached_json(cache_path, payload)
        return payload

    def fetch_schedule_by_date(
        self,
        date_str: str,
        *,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        """Fetch 7-day schedule week starting on `YYYY-MM-DD`.

        Caches permanently only when all games in the week are `FINAL` or `OFF`.
        """
        cache_path = self.cache_dir / "schedules" / f"schedule_{date_str}.json.gz"
        if not force_refresh:
            cached = read_cached_json(cache_path)
            if isinstance(cached, dict) and self._is_schedule_week_all_final(cached):
                return cached

        payload = self._get_json(f"/schedule/{date_str}")
        if self._is_schedule_week_all_final(payload):
            write_cached_json(cache_path, payload)
        return payload

    def fetch_schedule_live(self, date_str: str) -> dict[str, Any]:
        """Fetch the 7-day schedule week from `YYYY-MM-DD`, bypassing the schedule cache."""
        return self._get_json(f"/schedule/{date_str}")

    def fetch_club_schedule_season(
        self,
        team_tricode: str,
        season: int,
        *,
        is_active_season: bool = False,
        ttl_seconds: float = 900.0,
    ) -> dict[str, Any]:
        """Fetch `/v1/club-schedule-season/{TEAM}/{SEASON}`."""
        team_code = normalize_tricode(team_tricode)
        cache_path = self.cache_dir / "schedules" / f"club_{team_code}_{season}.json.gz"
        effective_ttl = ttl_seconds if is_active_season else None
        cached = read_cached_json(cache_path, ttl_seconds=effective_ttl)
        if isinstance(cached, dict):
            return cached

        payload = self._get_json(f"/club-schedule-season/{team_code}/{season}")
        write_cached_json(cache_path, payload)
        return payload

    def fetch_game_boxscore(
        self,
        game_id: int,
        *,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        """Fetch `/v1/gamecenter/{GAME_ID}/boxscore`.

        Once a game reaches `FINAL` or `OFF`, its raw JSON is cached permanently on disk
        and never re-downloaded.
        """
        cache_path = self.cache_dir / "boxscores" / f"{game_id}.json.gz"
        if not force_refresh:
            cached = read_cached_json(cache_path)
            if (
                isinstance(cached, dict)
                and str(cached.get("gameState", "")).upper() in FINAL_GAME_STATES
            ):
                return cached

        payload = self._get_json(f"/gamecenter/{game_id}/boxscore")
        if str(payload.get("gameState", "")).upper() in FINAL_GAME_STATES:
            write_cached_json(cache_path, payload)
        return payload

    def fetch_game_landing(
        self,
        game_id: int,
        *,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        """Fetch `/v1/gamecenter/{GAME_ID}/landing`."""
        cache_path = self.cache_dir / "landings" / f"{game_id}.json.gz"
        if not force_refresh:
            cached = read_cached_json(cache_path)
            if (
                isinstance(cached, dict)
                and str(cached.get("gameState", "")).upper() in FINAL_GAME_STATES
            ):
                return cached

        payload = self._get_json(f"/gamecenter/{game_id}/landing")
        if str(payload.get("gameState", "")).upper() in FINAL_GAME_STATES:
            write_cached_json(cache_path, payload)
        return payload

    def fetch_team_roster(
        self,
        team_tricode: str,
        *,
        ttl_seconds: float = 3600.0,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        """Fetch `/v1/roster/{TEAM}/current` with configurable TTL cache."""
        team_code = normalize_tricode(team_tricode)
        cache_path = self.cache_dir / "rosters" / f"{team_code}_current.json.gz"
        if not force_refresh:
            cached = read_cached_json(cache_path, ttl_seconds=ttl_seconds)
            if isinstance(cached, dict):
                return cached

        payload = self._get_json(f"/roster/{team_code}/current")
        write_cached_json(cache_path, payload)
        return payload

    def fetch_date_range_games(
        self,
        start_date: date,
        end_date: date,
    ) -> pl.DataFrame:
        """Incrementally fetch schedule weeks covering `[start_date, end_date]`."""
        if end_date < start_date:
            raise ValueError(f"end_date ({end_date}) must be >= start_date ({start_date}).")

        frames: list[pl.DataFrame] = []
        cursor = start_date
        while cursor <= end_date:
            payload = self.fetch_schedule_by_date(cursor.isoformat())
            week_df = parse_schedule_payload(payload)
            if not week_df.is_empty():
                frames.append(week_df)
            cursor += timedelta(days=7)

        if not frames:
            return pl.DataFrame(schema=SILVER_GAMES_SCHEMA)

        combined = pl.concat(frames, how="vertical")
        filtered = combined.filter(
            (pl.col("game_date") >= start_date) & (pl.col("game_date") <= end_date)
        )
        return filtered.unique(subset=["game_id"], keep="last").sort(
            ["game_date", "start_time_utc", "game_id"]
        )
