"""Schedule, rest, density, travel distance, and timezone shift calculators.

Module: `core/features/schedule.py`.

Handles back-to-backs (`is_b2b`), same-day doubleheader turnarounds (`event_seq`),
`k`-in-`m` night density (`games_last_4d`, `games_last_6d`, `is_3_in_4`, `is_4_in_6`),
geodesic haversine distance, and timezone shifts across month/year boundaries.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime
from typing import Final, NamedTuple
from zoneinfo import ZoneInfo

import polars as pl

from sports_ml.core.features.temporal import sort_events_chronologically

EARTH_RADIUS_KM: Final[float] = 6371.0088


def haversine_distance_km(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
) -> float:
    """Compute geodesic great-circle distance in kilometers between two coordinates."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)

    a = math.sin(d_phi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return float(EARTH_RADIUS_KM * c)


def timezone_shift_hours(
    tz_from: str,
    tz_to: str,
    reference_utc: datetime | None = None,
) -> float:
    """Compute UTC offset difference in hours (`offset(tz_to) - offset(tz_from)`)."""
    ref = reference_utc or datetime(2025, 1, 15, 12, 0, tzinfo=ZoneInfo("UTC"))
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=ZoneInfo("UTC"))

    offset_from = ref.astimezone(ZoneInfo(tz_from)).utcoffset()
    offset_to = ref.astimezone(ZoneInfo(tz_to)).utcoffset()
    sec_from = offset_from.total_seconds() if offset_from is not None else 0.0
    sec_to = offset_to.total_seconds() if offset_to is not None else 0.0
    return float((sec_to - sec_from) / 3600.0)


_HistoryEntry = tuple[date, datetime, float | None, float | None, str | None, float]


class _Leg(NamedTuple):
    rest_days: int
    is_b2b: bool
    is_doubleheader: bool
    turnaround_hours: float | None
    leg_km: float
    tz_delta: float


@dataclass
class _ScheduleOutputs:
    rest_days: list[int]
    is_b2b: list[bool]
    is_doubleheader: list[bool]
    turnaround: list[float | None]
    games_4d: list[int]
    games_6d: list[int]
    is_3_in_4: list[bool]
    is_4_in_6: list[bool]
    travel_prev: list[float]
    travel_3d: list[float]
    tz_shift: list[float]
    is_b2b_travel: list[bool]

    @classmethod
    def initial(cls, n_rows: int, max_rest_days: int) -> _ScheduleOutputs:
        return cls(
            rest_days=[max_rest_days] * n_rows,
            is_b2b=[False] * n_rows,
            is_doubleheader=[False] * n_rows,
            turnaround=[None] * n_rows,
            games_4d=[1] * n_rows,
            games_6d=[1] * n_rows,
            is_3_in_4=[False] * n_rows,
            is_4_in_6=[False] * n_rows,
            travel_prev=[0.0] * n_rows,
            travel_3d=[0.0] * n_rows,
            tz_shift=[0.0] * n_rows,
            is_b2b_travel=[False] * n_rows,
        )

    def to_series(self) -> list[pl.Series]:
        return [
            pl.Series("rest_days", self.rest_days, dtype=pl.Int32),
            pl.Series("is_b2b", self.is_b2b, dtype=pl.Boolean),
            pl.Series("is_same_day_doubleheader", self.is_doubleheader, dtype=pl.Boolean),
            pl.Series("turnaround_hours", self.turnaround, dtype=pl.Float64),
            pl.Series("games_last_4d", self.games_4d, dtype=pl.Int32),
            pl.Series("games_last_6d", self.games_6d, dtype=pl.Int32),
            pl.Series("is_3_in_4", self.is_3_in_4, dtype=pl.Boolean),
            pl.Series("is_4_in_6", self.is_4_in_6, dtype=pl.Boolean),
            pl.Series("travel_km_prev_game", self.travel_prev, dtype=pl.Float64),
            pl.Series("travel_km_last_3d", self.travel_3d, dtype=pl.Float64),
            pl.Series("tz_shift_hours", self.tz_shift, dtype=pl.Float64),
            pl.Series("is_b2b_with_travel", self.is_b2b_travel, dtype=pl.Boolean),
        ]


def _empty_schedule_columns() -> list[pl.Expr]:
    return [
        pl.lit(None, dtype=pl.Int32).alias("rest_days"),
        pl.lit(None, dtype=pl.Boolean).alias("is_b2b"),
        pl.lit(None, dtype=pl.Boolean).alias("is_same_day_doubleheader"),
        pl.lit(None, dtype=pl.Float64).alias("turnaround_hours"),
        pl.lit(None, dtype=pl.Int32).alias("games_last_4d"),
        pl.lit(None, dtype=pl.Int32).alias("games_last_6d"),
        pl.lit(None, dtype=pl.Boolean).alias("is_3_in_4"),
        pl.lit(None, dtype=pl.Boolean).alias("is_4_in_6"),
        pl.lit(None, dtype=pl.Float64).alias("travel_km_prev_game"),
        pl.lit(None, dtype=pl.Float64).alias("travel_km_last_3d"),
        pl.lit(None, dtype=pl.Float64).alias("tz_shift_hours"),
        pl.lit(None, dtype=pl.Boolean).alias("is_b2b_with_travel"),
    ]


def _leg_from_previous(
    ent_hist: list[_HistoryEntry],
    ev_date: date,
    start_utc: datetime,
    lat: float | None,
    lon: float | None,
    tz: str | None,
    max_rest_days: int,
) -> _Leg:
    if not ent_hist:
        return _Leg(max_rest_days, False, False, None, 0.0, 0.0)

    prev_date, prev_utc, prev_lat, prev_lon, prev_tz, _ = ent_hist[-1]
    raw_days = (ev_date - prev_date).days
    elapsed_hours = (start_utc - prev_utc).total_seconds() / 3600.0

    if raw_days <= 0:
        rest_days, is_b2b, is_dh = 0, False, True
    else:
        rest_days, is_b2b, is_dh = min(raw_days, max_rest_days), raw_days == 1, False

    if lat is not None and lon is not None and prev_lat is not None and prev_lon is not None:
        leg_km = haversine_distance_km(prev_lat, prev_lon, lat, lon)
    else:
        leg_km = 0.0

    if tz is not None and prev_tz is not None:
        tz_delta = timezone_shift_hours(prev_tz, tz, reference_utc=start_utc)
    else:
        tz_delta = 0.0
    return _Leg(rest_days, is_b2b, is_dh, float(elapsed_hours), leg_km, tz_delta)


def compute_schedule_features(
    df: pl.DataFrame,
    *,
    entity_col: str = "team",
    date_col: str = "game_date",
    max_rest_days: int = 7,
) -> pl.DataFrame:
    """Annotate chronological entity logs with rest days, B2B, doubleheader, density & travel.

    Schedule features depend strictly on pre-game schedule metadata (`start_time_utc`,
    `event_seq`, `game_date`, `venue_lat`, `venue_lon`, `venue_timezone`) at `<= t`
    and never inspect post-game scores or future dates.
    """
    sorted_df = sort_events_chronologically(df, extra_tiebreakers=[entity_col])
    if sorted_df.is_empty():
        return sorted_df.with_columns(*_empty_schedule_columns())

    rows = sorted_df.to_dicts()
    out = _ScheduleOutputs.initial(len(rows), max_rest_days)

    # Per-(entity, season) state history: list of (event_date, start_time_utc, lat, lon, tz, leg_km)
    history: dict[tuple[str, int], list[_HistoryEntry]] = {}

    for idx, row in enumerate(rows):
        entity = str(row[entity_col])
        season = int(row.get("season") or 0)
        start_utc: datetime = row["start_time_utc"]
        ev_date: date = (
            row[date_col] if date_col in row and row[date_col] is not None else start_utc.date()
        )
        lat = float(row["venue_lat"]) if row.get("venue_lat") is not None else None
        lon = float(row["venue_lon"]) if row.get("venue_lon") is not None else None
        tz = str(row["venue_timezone"]) if row.get("venue_timezone") is not None else None

        key = (entity, season)
        ent_hist = history.setdefault(key, [])

        leg = _leg_from_previous(ent_hist, ev_date, start_utc, lat, lon, tz, max_rest_days)
        out.rest_days[idx] = leg.rest_days
        out.is_b2b[idx] = leg.is_b2b
        out.is_doubleheader[idx] = leg.is_doubleheader
        out.turnaround[idx] = leg.turnaround_hours
        out.travel_prev[idx] = leg.leg_km
        out.tz_shift[idx] = leg.tz_delta
        out.is_b2b_travel[idx] = bool(leg.is_b2b and leg.leg_km > 1.0)

        # Record current appearance in entity history (strictly <= t)
        ent_hist.append((ev_date, start_utc, lat, lon, tz, leg.leg_km))

        # Count appearances in last 4 days [ev_date - 3d, ev_date] and 6 days [ev_date - 5d]
        g_4d = sum(1 for (d, _, _, _, _, _) in ent_hist if 0 <= (ev_date - d).days <= 3)
        g_6d = sum(1 for (d, _, _, _, _, _) in ent_hist if 0 <= (ev_date - d).days <= 5)
        km_3d = sum(km for (d, _, _, _, _, km) in ent_hist if 0 <= (ev_date - d).days <= 3)

        out.games_4d[idx] = g_4d
        out.games_6d[idx] = g_6d
        out.is_3_in_4[idx] = g_4d >= 3
        out.is_4_in_6[idx] = g_6d >= 4
        out.travel_3d[idx] = float(km_3d)

    return sorted_df.with_columns(*out.to_series())


def kickoff_local_hour_vs_body_clock(
    start_utc: datetime,
    body_clock_tz: str,
) -> float:
    """Return the wall-clock hour (`0.0 <= h < 24.0`) of `start_utc` on an entity's body clock.

    A West Coast team kicking off at 1:00 PM Eastern has a body-clock kickoff hour of `10.0`.
    Compare against the venue-local hour (same instant in the venue timezone) to size
    early/late body-clock disadvantages.
    """
    ref = start_utc if start_utc.tzinfo is not None else start_utc.replace(tzinfo=ZoneInfo("UTC"))
    local = ref.astimezone(ZoneInfo(body_clock_tz))
    return float(local.hour + local.minute / 60.0 + local.second / 3600.0)


def compute_weekly_cadence_features(
    df: pl.DataFrame,
    *,
    entity_col: str = "team",
    overtime_col: str | None = "went_to_overtime",
    short_week_max_days: float = 5.0,
    mini_bye_min_days: float = 9.0,
    post_bye_min_days: float = 13.0,
) -> pl.DataFrame:
    """Annotate once-per-week entity logs with exact kickoff-to-kickoff rest and bye flags.

    Features use only the entity's previous appearance in the same `season` (shifted by one
    within `[entity_col, season]`) and the current scheduled `start_time_utc`:
      * `rest_hours` / `days_rest`: exact elapsed time since the previous kickoff (null for
        the first appearance of a season).
      * `is_short_week`: `days_rest <= short_week_max_days`.
      * `is_post_mini_bye`: `mini_bye_min_days <= days_rest < post_bye_min_days`.
      * `is_post_bye`: `days_rest >= post_bye_min_days`.
      * `prior_game_was_overtime`: previous appearance's `overtime_col` flag (False if absent).
    """
    sorted_df = sort_events_chronologically(df, extra_tiebreakers=[entity_col])
    partition = [entity_col, "season"]
    prev_start = pl.col("start_time_utc").shift(1).over(partition)
    rest_hours = (pl.col("start_time_utc") - prev_start).dt.total_seconds().cast(
        pl.Float64
    ) / 3600.0
    out = sorted_df.with_columns(rest_hours.alias("rest_hours")).with_columns(
        (pl.col("rest_hours") / 24.0).alias("days_rest")
    )
    if overtime_col is not None and overtime_col in out.columns:
        prior_ot = pl.col(overtime_col).cast(pl.Boolean).shift(1).over(partition)
    else:
        prior_ot = pl.lit(False)
    return out.with_columns(
        (pl.col("days_rest") <= short_week_max_days).fill_null(False).alias("is_short_week"),
        ((pl.col("days_rest") >= mini_bye_min_days) & (pl.col("days_rest") < post_bye_min_days))
        .fill_null(False)
        .alias("is_post_mini_bye"),
        (pl.col("days_rest") >= post_bye_min_days).fill_null(False).alias("is_post_bye"),
        prior_ot.fill_null(False).alias("prior_game_was_overtime"),
    )
