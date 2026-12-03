## Summary
Add a sport-agnostic helper to convert fractional odds into decimal odds.

## Scope
1. **Core:** Add `fractional_to_decimal(numerator: int, denominator: int) -> float` in `src/sports_ml/core/market/fractional_odds.py`. For positive integers, return the unrounded float `1 + numerator / denominator`. Raise `ValueError` for zero, negative, non-integer, or boolean inputs.
2. **Tests:** Add offline deterministic tests in `tests/core/market/test_fractional_odds.py`.
3. **Docs:** Describe inputs, output, and validation in the public docstring.

## Leakage & data considerations
N/A: arithmetic only; market data remains evaluation-only and is not introduced into model features.

## Acceptance criteria
- [ ] 5/2 returns 3.5, 1/1 returns 2.0, and 1/4 returns 1.25.
- [ ] Invalid values in either argument raise `ValueError`, including booleans.
- [ ] Tests are offline and deterministic; no other files are modified by the generated proposal.
- [ ] The public docstring describes the contract.

## Out of scope
- String parsing, reverse conversion, CLI, ingestion, betting recommendations, and model changes.
- Integer values too large for Python float arithmetic.
