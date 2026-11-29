"""Shared-helper tests for `core/data/frames`, `core/data/http`, `core/market/odds`,
`core/market/market` firewall and
`core/features/temporal.pregame_share_expr` (consolidated from per-sport copies)."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta, timezone

import httpx
import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from sports_ml.core.data.frames import (
    cast_to_schema,
    float_column,
    parse_utc_timestamp,
    safe_div,
    safe_ratio,
    to_utc,
)
from sports_ml.core.data.http import is_retryable
from sports_ml.core.features.temporal import pregame_share_expr
from sports_ml.core.market.market import (
    assert_zero_odds_contamination,
    filter_forbidden_market_columns,
    strip_market_columns_from_frame,
)
from sports_ml.core.market.odds import iter_event_markets, parse_commence_date


def test_cast_to_schema_casts_fills_and_orders() -> None:
    schema: dict[str, pl.DataType] = {"a": pl.Int64(), "b": pl.Float64(), "c": pl.Utf8()}
    out = cast_to_schema(pl.DataFrame({"b": [1, 2], "a": ["3", "4"], "extra": [0, 0]}), schema)
    assert out.columns == ["a", "b", "c"]
    assert out.schema == pl.Schema(schema)
    assert out["a"].to_list() == [3, 4]
    assert out["c"].null_count() == 2
    assert cast_to_schema(pl.DataFrame(), schema).schema == pl.Schema(schema)


def test_safe_ratio_and_safe_div_guard_non_positive_denominators() -> None:
    df = pl.DataFrame({"n": [1.0, 2.0, 3.0], "d": [2.0, 0.0, -1.0]})
    assert df.select(safe_ratio(pl.col("n"), pl.col("d")))["n"].to_list() == [0.5, None, None]
    out = safe_div(np.array([1.0, 2.0, 3.0]), np.array([2.0, 0.0, 1e-13]))
    assert out.tolist() == [0.5, 0.0, 0.0]


def test_float_column_casts_fills_nulls_and_defaults_when_absent() -> None:
    df = pl.DataFrame({"a": [1, None, 3], "s": ["1.5", None, "2"]})
    assert float_column(df, "a", 9.0).tolist() == [1.0, 9.0, 3.0]
    assert float_column(df, "s", 0.0).tolist() == [1.5, 0.0, 2.0]
    absent = float_column(df, "missing", 4.5)
    assert absent.tolist() == [4.5, 4.5, 4.5] and absent.dtype == np.float64


def test_utc_coercion_and_timestamp_parsing() -> None:
    naive = datetime(2025, 4, 1, 12, 0)
    assert to_utc(naive) == datetime(2025, 4, 1, 12, 0, tzinfo=UTC)
    est = datetime(2025, 4, 1, 12, 0, tzinfo=timezone(timedelta(hours=-5)))
    assert to_utc(est) == datetime(2025, 4, 1, 17, 0, tzinfo=UTC)

    fallback = date(2025, 4, 1)
    assert parse_utc_timestamp("2025-04-01T18:05:00Z", fallback, fallback_hour_utc=9) == datetime(
        2025, 4, 1, 18, 5, tzinfo=UTC
    )
    assert parse_utc_timestamp("2025-04-01T18:05:00", fallback, fallback_hour_utc=9).tzinfo == UTC
    assert parse_utc_timestamp(None, fallback, fallback_hour_utc=9).hour == 9
    assert parse_utc_timestamp("garbage", fallback, fallback_hour_utc=23).hour == 23


def _status_error(code: int) -> httpx.HTTPStatusError:
    request = httpx.Request("GET", "https://example.test")
    return httpx.HTTPStatusError(
        "boom", request=request, response=httpx.Response(code, request=request)
    )


@pytest.mark.parametrize(
    ("code", "default", "client_errors"),
    [(404, False, False), (400, False, True), (429, True, True), (503, True, True)],
)
def test_is_retryable_status_policies(code: int, default: bool, client_errors: bool) -> None:
    exc = _status_error(code)
    assert is_retryable(exc) is default
    assert is_retryable(exc, retry_client_errors=True) is client_errors


def test_is_retryable_transport_and_other_errors() -> None:
    assert is_retryable(httpx.ConnectError("down"))
    assert not is_retryable(ValueError("nope"))


def test_odds_api_traversal_helpers() -> None:
    event = {
        "commence_time": "2025-01-01T02:00:00Z",
        "bookmakers": [
            {"markets": [{"key": "h2h", "outcomes": [{"name": "A"}]}, {"key": "totals"}]},
            {"markets": None},
            {},
        ],
    }
    assert parse_commence_date(event) == date(2025, 1, 1)
    assert parse_commence_date({"commence_time": "bad"}) is None
    assert parse_commence_date({}) is None
    assert list(iter_event_markets(event)) == [("h2h", [{"name": "A"}]), ("totals", [])]


def test_market_firewall_trio() -> None:
    cols = ["elo_diff_pre", "market_prob_home", "Closing_ODDS", "xg_share"]
    assert filter_forbidden_market_columns(cols) == ("elo_diff_pre", "xg_share")
    assert_zero_odds_contamination(["elo_diff_pre"])
    with pytest.raises(ValueError, match="Market/odds contamination detected"):
        assert_zero_odds_contamination(cols)
    df = pl.DataFrame({c: [1] for c in cols})
    assert strip_market_columns_from_frame(df).columns == ["elo_diff_pre", "xg_share"]
    clean = df.select("elo_diff_pre")
    assert strip_market_columns_from_frame(clean) is clean


def test_pregame_share_expr_is_shifted_and_future_invariant() -> None:
    base = pl.DataFrame(
        {
            "team": ["A"] * 4,
            "f": [3.0, 1.0, 2.0, 9.0],
            "a": [1.0, 1.0, 2.0, 9.0],
        }
    )
    expr = pregame_share_expr("f", "a", window=2, group_by="team").alias("share")
    out = base.with_columns(expr)["share"].to_list()
    assert out[0] is None
    assert out[1] == pytest.approx(0.75)
    assert out[2] == pytest.approx(4.0 / 6.0)

    mutated = base.with_columns(
        pl.when(pl.int_range(pl.len()) >= 2)
        .then(pl.col("f") * 100)
        .otherwise(pl.col("f"))
        .alias("f")
    )
    assert_frame_equal(
        base.with_columns(expr).head(2).select("share"),
        mutated.with_columns(expr).head(2).select("share"),
    )
