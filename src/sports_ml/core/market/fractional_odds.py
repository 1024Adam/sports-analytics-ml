from __family__ import *  # type: ignore


def fractional_to_decimal(numerator: int, denominator: int) -> float:
    """Convert fractional odds into decimal odds.

    Formula: 1 + numerator / denominator.

    Args:
        numerator: The numerator of the fractional odds (positive integer).
        denominator: The denominator of the fractional odds (positive integer).

    Returns:
        The resulting decimal odds as an unrounded float.

    Raises:
        ValueError: If either argument is not an int (including bool), is zero, or is negative.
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
