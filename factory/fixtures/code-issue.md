## Summary
Provide a sport-agnostic conversion from decimal odds to American odds for callers that need the inverse of the existing American-to-decimal conversion.

## Scope
1. **Core:** Add `decimal_to_american` in `src/sports_ml/core/market/odds_conversion.py`. It accepts a finite decimal-odds value greater than 1 and returns unrounded American odds as a float. Use positive odds for decimal values of 2 or greater and negative odds below 2. Raise `ValueError` for invalid or non-finite numeric values.
2. **Tests:** Add offline deterministic tests in `tests/core/market/test_odds_conversion.py`, including round trips through the existing `sports_ml.core.market.market.american_to_decimal` conversion.
3. **Docs:** Document the input, output, even-odds convention, and validation in the helper's public docstring.

## Leakage & data considerations
N/A: this is arithmetic conversion only. Market data remains evaluation-only and is not introduced into model features.

## Acceptance criteria
- [ ] Decimal odds 1.5, 2.0, and 2.5 return -200.0, +100.0, and +150.0 respectively without rounding.
- [ ] Zero, negative, 1.0, infinity, and NaN raise `ValueError`.
- [ ] Representative positive and negative American odds round-trip through the existing American-to-decimal conversion within floating-point tolerance.
- [ ] The public docstring describes the inputs, output, even-odds convention, and errors.
- [ ] The implementation and tests require no network access and modify no other files.

## Out of scope
- CLI, ingestion, betting recommendations, and model changes.
- Changing existing odds conversions or adding market data to features.
