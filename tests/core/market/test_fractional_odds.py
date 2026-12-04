from __future__ import annotations

import pytest

from sports_ml.core.market.fractional_odds import fractional_to_decimal


@pytest.mark.parametrize(
    ("num", "den", "expected"),
    [
        (5, 2, 3.5),
        (1, 1, 2.0),
        (1, 4, 1.25),
        (10, 1, 11.0),
    ],
)
def test_fractional_to_decimal_valid(num: int, den: int, expected: float) -> None:
    assert fractional_to_decimal(num, den) == expected


@pytest.mark.parametrize(
    ("num", "den"),
    [
        (0, 2),
        (5, 0),
        (-5, 2),
        (5, -2),
        (0, 0),
    ],
)
def test_fractional_to_decimal_non_positive(num: int, den: int) -> None:
    with pytest.raises(ValueError):
        fractional_to_decimal(num, den)


@pytest.mark.parametrize(
    ("num", "den"),
    [
        (True, 2),
        (5, False),
        (1.5, 2),
        (5, 2.5),
        ("5", 2),
        (5, "2"),
        (None, 2),
    ],
)
def test_fractional_to_decimal_invalid_types(num: int, den: int) -> None:
    with pytest.raises(ValueError):
        fractional_to_decimal(num, den)  # type: ignore[arg-type]
