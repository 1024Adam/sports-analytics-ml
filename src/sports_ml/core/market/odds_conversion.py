from __future__ import annotations

import math


def decimal_to_american(decimal_odds: float) -> float:
    """Convert decimal odds to American odds.

    Args:
        decimal_odds: A finite float representing decimal odds strictly greater than 1.0.

    Returns:
        A float representing American odds (unrounded).

    Even-odds convention:
        - Decimal odds of exactly 2.0 return +100.0.
        - Decimal odds greater than 2.0 return positive American odds (+100 * (decimal_odds - 1)).
        - Decimal odds between 1.0 (exclusive) and 2.0 return negative American odds
          (-100 / (decimal_odds - 1)).

    Raises:
        ValueError: If decimal_odds is not a finite float, or is less than or equal to 1.0.
    """
    if not isinstance(decimal_odds, (int, float)):
        raise ValueError("Decimal odds must be a numeric value.")

    if not math.isfinite(decimal_odds):
        raise ValueError("Decimal odds must be a finite number.")

    if decimal_odds <= 1.0:
        raise ValueError("Decimal odds must be strictly greater than 1.0.")

    if decimal_odds >= 2.0:
        return 100.0 * (decimal_odds - 1.0)

    return -100.0 / (decimal_odds - 1.0)
