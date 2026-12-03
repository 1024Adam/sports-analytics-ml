"""Fractional odds conversion module."""


def fractional_to_decimal(numerator: int, denominator: int) -> float:
    """Convert fractional odds to decimal odds.

    Args:
        numerator: The numerator of the fractional odds (must be a positive integer).
        denominator: The denominator of the fractional odds (must be a positive integer).

    Returns:
        The decimal odds as a float (1 + numerator / denominator).

    Raises:
        ValueError: If either numerator or denominator is not an integer,
            is a boolean (since bool is a subclass of int in Python),
            or is less than or equal to zero.
    """
    if isinstance(numerator, bool) or not isinstance(numerator, int):
        raise ValueError("Numerator must be an integer.")
    if isinstance(denominator, bool) or not isinstance(denominator, int):
        raise ValueError("Denominator must be an integer.")

    if numerator <= 0:
        raise ValueError("Numerator must be a positive integer.")
    if denominator <= 0:
        raise ValueError("Denominator must be a positive integer.")

    return 1.0 + float(numerator) / float(denominator)
