"""Trusted acceptance checks for the source-free odds conversion proof."""

import math

from sports_ml.core.market.market import american_to_decimal
from sports_ml.core.market.odds_conversion import decimal_to_american


def main() -> None:
    for decimal, american in ((1.5, -200.0), (2.0, 100.0), (2.5, 150.0)):
        assert math.isclose(decimal_to_american(decimal), american)
    assert math.isclose(decimal_to_american(1.99), -100.0 / 0.99)
    assert math.isclose(decimal_to_american(2.125), 112.5)
    for invalid in (0.0, -1.0, 1.0, math.inf, -math.inf, math.nan):
        try:
            decimal_to_american(invalid)
        except ValueError:
            continue
        raise AssertionError(f"Expected ValueError for {invalid!r}")
    for american in (-250.0, -110.0, 100.0, 175.0, 350.0):
        assert math.isclose(decimal_to_american(american_to_decimal(american)), american)


if __name__ == "__main__":
    main()
