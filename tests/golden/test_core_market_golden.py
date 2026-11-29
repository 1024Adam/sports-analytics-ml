"""Golden regression digests for `evaluate_market_edge` and line-market evaluation (Phase 5)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from sports_ml.core.market.market import (
    MarketEdgeReport,
    american_to_decimal,
    devig_probabilities,
    evaluate_market_edge,
    evaluate_spread_betting,
    evaluate_total_betting,
)
from tests.golden.digest import digest

_N = 60


def _binary_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(11)
    market = rng.uniform(0.25, 0.75, size=_N)
    model = np.clip(market + rng.normal(0.0, 0.07, size=_N), 0.02, 0.98)
    y = (rng.uniform(size=_N) < market).astype(np.int64)
    odds = np.column_stack([1.0 / market * 1.04, 1.0 / (1.0 - market) * 1.04])
    return model, market, y, odds


def _three_way_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(12)
    raw = rng.dirichlet([4.0, 2.5, 3.0], size=_N)
    market = raw
    model = rng.dirichlet([4.0, 2.5, 3.0], size=_N) * 0.5 + raw * 0.5
    y = np.array([rng.choice(3, p=p) for p in market], dtype=np.int64)
    odds = 1.0 / market * 1.05
    return model, market, y, odds


def _case_binary_1d() -> MarketEdgeReport:
    model, market, y, _ = _binary_inputs()
    return evaluate_market_edge(model, market, y)


def _case_binary_1d_odds() -> MarketEdgeReport:
    model, market, y, odds = _binary_inputs()
    return evaluate_market_edge(
        model, market, y, decimal_odds=odds, thresholds=(0.01, 0.03, 0.9), kelly_fraction=0.5
    )


def _case_binary_2d() -> MarketEdgeReport:
    model, market, y, _ = _binary_inputs()
    return evaluate_market_edge(
        np.column_stack([model, 1.0 - model]),
        np.column_stack([market, 1.0 - market]),
        y,
        thresholds=(0.0, 0.05),
        max_kelly_stake=0.02,
        n_bins=5,
    )


def _case_three_way() -> MarketEdgeReport:
    model, market, y, _ = _three_way_inputs()
    return evaluate_market_edge(model, market, y, thresholds=(0.02, 0.05, 0.5))


def _case_three_way_odds() -> MarketEdgeReport:
    model, market, y, odds = _three_way_inputs()
    return evaluate_market_edge(model, market, y, decimal_odds=odds, thresholds=(0.01, 0.04))


_EDGE_CASES = [
    ("binary_1d", _case_binary_1d, "37db401ac5918931"),
    ("binary_1d_odds", _case_binary_1d_odds, "161803a23d0a756b"),
    ("binary_2d", _case_binary_2d, "e10c6917c52c81cf"),
    ("three_way", _case_three_way, "4628468baddff32b"),
    ("three_way_odds", _case_three_way_odds, "0f4e7c2ba3516de5"),
]


@pytest.mark.parametrize(("name", "build", "expected"), _EDGE_CASES)
def test_evaluate_market_edge_golden(
    name: str, build: Callable[[], MarketEdgeReport], expected: str
) -> None:
    assert digest(build()) == expected, name


def test_evaluate_market_edge_errors_golden() -> None:
    model, market, y, odds = _binary_inputs()
    with pytest.raises(ValueError, match="equal non-zero size"):
        evaluate_market_edge(model[:-1], market, y)
    with pytest.raises(ValueError, match=r"decimal_odds shape"):
        evaluate_market_edge(model, market, y, decimal_odds=odds[:, :1])
    m3, k3, y3, _ = _three_way_inputs()
    with pytest.raises(ValueError, match="shapes must match"):
        evaluate_market_edge(m3, k3[:-1], y3)


def test_line_betting_golden() -> None:
    rng = np.random.default_rng(13)
    closing = np.round(rng.normal(-2.0, 6.0, size=_N) * 2.0) / 2.0
    actual = np.round(-closing + rng.normal(0.0, 10.0, size=_N))
    model = -closing + rng.normal(0.0, 2.5, size=_N)
    taken = closing + rng.choice([-1.0, 0.0, 0.5], size=_N)
    total_close = np.round(rng.normal(44.0, 4.0, size=_N) * 2.0) / 2.0
    total_actual = np.round(total_close + rng.normal(0.0, 9.0, size=_N))
    total_model = total_close + rng.normal(0.0, 2.0, size=_N)
    spread = evaluate_spread_betting(model, closing, actual, taken_spread_home=taken)
    total = evaluate_total_betting(
        total_model, total_close, total_actual, taken_total=total_close - 0.5, thresholds=(1, 2)
    )
    plain = evaluate_spread_betting(model, closing, actual)
    assert digest([spread, total, plain]) == "69245c18653b0769"


def test_devig_and_conversion_golden() -> None:
    odds = np.array([[1.9, 2.0, 4.0], [2.5, 3.1, 2.9]])
    out = [devig_probabilities(odds, m) for m in ("power", "multiplicative", "shin")]
    out.append(american_to_decimal(np.array([-150.0, 120.0])))
    assert digest(out) == "44fcf7f78f180f9a"
