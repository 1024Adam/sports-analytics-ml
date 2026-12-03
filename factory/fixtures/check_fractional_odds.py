"""Trusted acceptance checks for the fractional-odds proof."""

from sports_ml.core.market.fractional_odds import fractional_to_decimal


def main() -> None:
    for numerator, denominator, expected in (
        (5, 2, 3.5),
        (1, 1, 2.0),
        (1, 4, 1.25),
        (1, 3, 1 + 1 / 3),
    ):
        actual = fractional_to_decimal(numerator, denominator)
        assert isinstance(actual, float) and actual == expected
    for invalid in (0, -1, True, False, 1.5, float("inf"), float("nan"), "1", None):
        for numerator, denominator in ((invalid, 2), (2, invalid)):
            try:
                fractional_to_decimal(numerator, denominator)
            except ValueError:
                continue
            raise AssertionError(f"Expected ValueError for {numerator!r}, {denominator!r}")


if __name__ == "__main__":
    main()
