"""Tests for fractional odds conversion."""

import unittest

from sports_ml.core.market.fractional_odds import fractional_to_decimal


class TestFractionalOdds(unittest.TestCase):
    """Test suite for fractional_to_decimal."""

    def test_valid_conversions(self) -> None:
        """Test valid fractional odds conversions."""
        self.assertAlmostEqual(fractional_to_decimal(5, 2), 3.5)
        self.assertAlmostEqual(fractional_to_decimal(1, 1), 2.0)
        self.assertAlmostEqual(fractional_to_decimal(1, 4), 1.25)

    def test_invalid_arguments(self) -> None:
        """Test that invalid arguments raise ValueError."""
        invalid_inputs = [
            (0, 1),
            (1, 0),
            (-1, 2),
            (1, -2),
            (0, 0),
        ]
        for num, den in invalid_inputs:
            with self.assertRaises(ValueError):
                fractional_to_decimal(num, den)

    def test_boolean_inputs(self) -> None:
        """Test that boolean inputs raise ValueError since bool is a subclass of int."""
        booleans = [True, False]
        for b in booleans:
            with self.assertRaises(ValueError):
                fractional_to_decimal(b, 1)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                fractional_to_decimal(1, b)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
