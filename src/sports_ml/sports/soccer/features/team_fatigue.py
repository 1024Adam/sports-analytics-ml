"""Cross-competition rest, UEFA travel, and fixture-congestion features (`team_fatigue.py`)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

import polars as pl

from sports_ml.core.features.schedule import haversine_distance_km
from sports_ml.sports.soccer.constants import get_stadium_metadata, normalize_soccer_club
from sports_ml.sports.soccer.ingestion.non_league_fixtures import (
    EUROPEAN_COMPETITION_TYPES,
    normalize_competition_type,
    resolve_fixture_venue_coords,
)

# (start_time_utc, match_date, comp_type, is_home, venue_lat, venue_lon, extra_time)
_TimelineEntry = tuple[datetime, date, str, bool, float, float, bool]
_Timelines = dict[tuple[str, int], list[_TimelineEntry]]


@dataclass(frozen=True)
class _RowFatigue:
    """Fatigue outputs for one target row (defaults apply when no prior match exists)."""

    true_rest: float
    midweek_euro: int
    midweek_away_euro: int
    euro_travel_7d: float
    all_comp_14d: int
    all_comp_28d: int
    cup_et_7d: int


def _add_timeline_entry(
    timeline_by_team: _Timelines,
    team_raw: str,
    opp_raw: str,
    season_val: int,
    start_utc: datetime,
    m_date: date,
    comp_raw: str,
    is_home_val: bool,
    v_lat: float | None,
    v_lon: float | None,
    et_val: bool,
) -> None:
    t_code = normalize_soccer_club(team_raw)
    o_code = normalize_soccer_club(opp_raw)
    c_type = normalize_competition_type(comp_raw)
    lat_f, lon_f = resolve_fixture_venue_coords(t_code, o_code, c_type, is_home_val, v_lat, v_lon)
    utc_norm = start_utc.astimezone(UTC) if start_utc.tzinfo else start_utc.replace(tzinfo=UTC)
    timeline_by_team.setdefault((t_code, season_val), []).append(
        (utc_norm, m_date, c_type, is_home_val, lat_f, lon_f, et_val)
    )


def _add_row_entry(timeline_by_team: _Timelines, r: dict[str, Any], season_val: int) -> None:
    s_utc: datetime = r["start_time_utc"]
    d_val: date = r.get("match_date") or r.get("game_date") or s_utc.date()
    _add_timeline_entry(
        timeline_by_team,
        str(r["team"]),
        str(r.get("opponent") or ""),
        season_val,
        s_utc,
        d_val,
        str(r.get("competition_type") or "EPL"),
        bool(r.get("is_home", True)),
        float(r["venue_lat"]) if r.get("venue_lat") is not None else None,
        float(r["venue_lon"]) if r.get("venue_lon") is not None else None,
        bool(r.get("extra_time_played", False)),
    )


def _build_timelines(
    target_df: pl.DataFrame, all_comp_schedule_df: pl.DataFrame | None
) -> _Timelines:
    """Build the unified per-(team, season) timeline of all competitive appearances."""
    timeline_by_team: _Timelines = {}

    for r in target_df.iter_rows(named=True):
        _add_row_entry(timeline_by_team, r, int(r["season"]))

    if all_comp_schedule_df is not None and not all_comp_schedule_df.is_empty():
        for r in all_comp_schedule_df.iter_rows(named=True):
            s_utc: datetime = r["start_time_utc"]
            d_val: date = r.get("match_date") or r.get("game_date") or s_utc.date()
            season_val = int(
                r.get("season") or (d_val.year if d_val.month >= 7 else d_val.year - 1)
            )
            _add_row_entry(timeline_by_team, r, season_val)

    # Deduplicate (team, season) timelines by (match_date, comp_type) keeping latest metadata
    dedup_timelines: _Timelines = {}
    for key, entries in timeline_by_team.items():
        by_date_comp: dict[tuple[date, str], _TimelineEntry] = {}
        for item in sorted(entries, key=lambda x: x[0]):
            by_date_comp[(item[1], item[2])] = item
        dedup_timelines[key] = sorted(by_date_comp.values(), key=lambda x: (x[0], x[1]))
    return dedup_timelines


def _row_fatigue(
    r: dict[str, Any], dedup_timelines: _Timelines, max_rest_days: float
) -> _RowFatigue:
    t_code = normalize_soccer_club(str(r["team"]))
    season_val = int(r["season"])
    s_utc = r["start_time_utc"]
    curr_utc = s_utc.astimezone(UTC) if s_utc.tzinfo else s_utc.replace(tzinfo=UTC)
    curr_date: date = r.get("match_date") or r.get("game_date") or curr_utc.date()

    home_meta = get_stadium_metadata(t_code)
    home_lat = home_meta.latitude if home_meta is not None else 51.5074
    home_lon = home_meta.longitude if home_meta is not None else -0.1278

    t_entries = dedup_timelines.get((t_code, season_val), [])
    # Strictly prior matches (< curr_utc, and not the same EPL fixture on curr_date)
    prior_entries = [
        e for e in t_entries if e[0] < curr_utc and not (e[1] == curr_date and e[2] == "EPL")
    ]

    true_rest = float(max_rest_days)
    midweek_euro = 0
    midweek_away_euro = 0
    euro_travel_7d = 0.0
    cup_et_7d = 0

    if prior_entries:
        last_utc, last_date, _, _, _, _, _ = prior_entries[-1]
        raw_days = float((curr_date - last_date).days)
        if raw_days <= 0.0:
            raw_days = max(0.0, (curr_utc - last_utc).total_seconds() / 86400.0)
        true_rest = min(float(max_rest_days), raw_days)

        has_euro_5d = False
        has_away_euro_5d = False
        euro_km_7d = 0.0
        has_et_7d = False

        for _, p_date, p_comp, p_home, p_lat, p_lon, p_et in prior_entries:
            days_ago = (curr_date - p_date).days
            if 0 < days_ago <= 5 and p_comp in EUROPEAN_COMPETITION_TYPES:
                has_euro_5d = True
                if not p_home:
                    has_away_euro_5d = True
            if 0 < days_ago <= 7:
                if p_et:
                    has_et_7d = True
                if p_comp in EUROPEAN_COMPETITION_TYPES and not p_home:
                    # Round-trip distance from club's home stadium to European away venue
                    one_way = haversine_distance_km(home_lat, home_lon, p_lat, p_lon)
                    euro_km_7d += 2.0 * one_way

        midweek_euro = 1 if has_euro_5d else 0
        midweek_away_euro = 1 if has_away_euro_5d else 0
        euro_travel_7d = float(euro_km_7d)
        cup_et_7d = 1 if has_et_7d else 0

    # Window counts include current match (+1) plus prior matches in [curr_date - 13d]
    prior_14d = sum(1 for e in prior_entries if 0 <= (curr_date - e[1]).days <= 13)
    prior_28d = sum(1 for e in prior_entries if 0 <= (curr_date - e[1]).days <= 27)
    return _RowFatigue(
        true_rest=true_rest,
        midweek_euro=midweek_euro,
        midweek_away_euro=midweek_away_euro,
        euro_travel_7d=euro_travel_7d,
        all_comp_14d=1 + prior_14d,
        all_comp_28d=1 + prior_28d,
        cup_et_7d=cup_et_7d,
    )


def compute_cross_competition_fatigue_features(
    target_df: pl.DataFrame,
    all_comp_schedule_df: pl.DataFrame | None = None,
    *,
    max_rest_days: float = 7.0,
) -> pl.DataFrame:
    """Annotate EPL team rows with cross-competition rest, UEFA travel, and congestion features.

    Queries the unified all-competition timeline (`strictly < T_match`) before every
    EPL fixture to compute:
    - `true_all_comp_rest_days`: Calendar days since the club's last competitive match in
      any competition (capped at `max_rest_days`, default `7.0`).
    - `had_midweek_european_match`: Binary indicator (`1` if the club played a `UCL` /
      `UEL` / `UECL` fixture within the last 5 days).
    - `had_midweek_away_european_match`: Binary indicator (`1` if the club played an away
      `UCL` / `UEL` / `UECL` fixture within the last 5 days).
    - `european_travel_km_last_7d`: Total round-trip geodesic distance (km) traveled for
      away European fixtures in the prior 7 days.
    - `all_comp_matches_last_14d` & `all_comp_matches_last_28d`: True multi-competition
      fixture density (including the current match, matching `matches_last_14d` semantics).
    - `cup_extra_time_last_7d`: Binary indicator (`1` if the club played extra time in any
      competition within the prior 7 days).
    """
    if target_df.is_empty():
        return target_df.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("true_all_comp_rest_days"),
            pl.lit(None, dtype=pl.Int8).alias("had_midweek_european_match"),
            pl.lit(None, dtype=pl.Int8).alias("had_midweek_away_european_match"),
            pl.lit(None, dtype=pl.Float64).alias("european_travel_km_last_7d"),
            pl.lit(None, dtype=pl.Int32).alias("all_comp_matches_last_14d"),
            pl.lit(None, dtype=pl.Int32).alias("all_comp_matches_last_28d"),
            pl.lit(None, dtype=pl.Int8).alias("cup_extra_time_last_7d"),
        )

    dedup_timelines = _build_timelines(target_df, all_comp_schedule_df)
    rows = [
        _row_fatigue(r, dedup_timelines, max_rest_days) for r in target_df.iter_rows(named=True)
    ]

    return target_df.with_columns(
        pl.Series("true_all_comp_rest_days", [f.true_rest for f in rows], dtype=pl.Float64),
        pl.Series("had_midweek_european_match", [f.midweek_euro for f in rows], dtype=pl.Int8),
        pl.Series(
            "had_midweek_away_european_match", [f.midweek_away_euro for f in rows], dtype=pl.Int8
        ),
        pl.Series("european_travel_km_last_7d", [f.euro_travel_7d for f in rows], dtype=pl.Float64),
        pl.Series("all_comp_matches_last_14d", [f.all_comp_14d for f in rows], dtype=pl.Int32),
        pl.Series("all_comp_matches_last_28d", [f.all_comp_28d for f in rows], dtype=pl.Int32),
        pl.Series("cup_extra_time_last_7d", [f.cup_et_7d for f in rows], dtype=pl.Int8),
    )
