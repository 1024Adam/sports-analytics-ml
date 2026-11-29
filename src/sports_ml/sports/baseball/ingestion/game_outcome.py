"""Final-score outcome encoding shared by the MLB and NPB schedule parsers."""

from __future__ import annotations


def score_outcome(home_runs: int, away_runs: int) -> tuple[int, int, int]:
    """Return `(outcome_1x2, home_win, is_tie)` for a completed game (0=home, 1=draw, 2=away)."""
    if home_runs > away_runs:
        return (0, 1, 0)
    if home_runs < away_runs:
        return (2, 0, 0)
    return (1, 0, 1)
