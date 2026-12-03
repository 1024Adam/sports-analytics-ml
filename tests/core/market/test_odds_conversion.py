from __future__ import annotations

import math

import pytest

from sports_ml.core.market.market import american_to_decimal
from sports_ml.core.market.odds_conversion import decimal_to_american


@pytest.mark.parametrize(
    ("decimal_val", "expected_american"),
    [
        (1.5, -200.0),
        (2.0, 100.0),
        (2.5, 150.0),
        (1.25, -400.0),
        (5.0, 400.0),
    ],
)
def test_decimal_to_american_success(decimal_val: float, expected_american: float) -> None:
    assert math.isclose(decimal_to_american(decimal_val), expected_american, rel_tol=1e-9)


@pytest.mark.parametrize(
    "invalid_val",
    [
        0.0,
        1.0,
        0.99,
        -1.5,
        float("inf"),
        float("-inf"),
        float("nan"),
    ],
)
def test_decimal_to_american_invalid(invalid_val: float) -> None:
    with pytest.raises(ValueError):
        decimal_to_american(invalid_val)


@pytest.mark.parametrize(
    "american_val",
    [
        -200.0,
        -150.0,
        -110.0,
        100.0,
        150.0,
        200.0,
        400.0,
    ],
)
def test_odds_conversion_round_trip(american_val: float) -> None:
    dec = american_to_decimal(american_val)
    back_to_american = decimal_to_american(dec)
    assert math.isclose(back_to_american, american_val, rel_tol=1e-9)
