"""Golden regression digests for `compute_schedule_features` (Phase 5 split)."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import polars as pl

from sports_ml.core.features.schedule import compute_schedule_features
from tests.golden.digest import digest

_VENUES = {
    "BOS": (42.366, -71.062, "America/New_York"),
    "TOR": (43.643, -79.379, "America/Toronto"),
    "LAK": (34.043, -118.267, "America/Los_Angeles"),
    "EDM": (53.546, -113.498, "America/Edmonton"),
}


def _log() -> pl.DataFrame:
    teams = list(_VENUES)
    start = datetime(2024, 10, 1, 23, 0, tzinfo=UTC)
    rows: list[dict[str, object]] = []
    # Dense cadence (B2B, 3-in-4, 4-in-6), a doubleheader, long gaps, and two seasons
    offsets = [0, 1, 2, 3, 5, 5, 9, 20, 21]
    for t_idx, team in enumerate(teams):
        for g_idx, off in enumerate(offsets):
            kick = start + timedelta(days=off + t_idx, hours=(g_idx % 2) * 3)
            venue = _VENUES[teams[(t_idx + g_idx) % 4]]
            rows.append(
                {
                    "team": team,
                    "season": 20242025 if off < 20 else 20252026,
                    "event_id": 1000 + t_idx * 100 + g_idx,
                    "event_seq": 2 if (g_idx == 5) else 1,
                    "start_time_utc": kick,
                    "game_date": kick.date(),
                    "venue_lat": venue[0] if (t_idx, g_idx) != (1, 3) else None,
                    "venue_lon": venue[1],
                    "venue_timezone": venue[2] if (t_idx, g_idx) != (2, 4) else None,
                }
            )
    return pl.DataFrame(rows)


def test_schedule_features_default_golden() -> None:
    assert digest(compute_schedule_features(_log())) == "fe2fdba8dc2fd64b"


def test_schedule_features_custom_columns_golden() -> None:
    df = _log().rename({"team": "club", "game_date": "match_date"})
    df = df.with_columns(
        pl.when(pl.col("event_id") % 7 == 0)
        .then(None)
        .otherwise(pl.col("match_date"))
        .cast(pl.Date)
        .alias("match_date")
    )
    out = compute_schedule_features(df, entity_col="club", date_col="match_date", max_rest_days=4)
    assert digest(out) == "2b14061b58a64f63"


def test_schedule_features_missing_date_col_and_empty_golden() -> None:
    no_date = _log().drop("game_date").with_columns(pl.lit(date(2024, 1, 1)).alias("unused"))
    populated = compute_schedule_features(no_date.head(12))
    empty = compute_schedule_features(_log().head(0))
    assert digest([populated, empty]) == "6f04a014777ede65"
