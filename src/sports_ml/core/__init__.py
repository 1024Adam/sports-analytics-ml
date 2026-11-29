"""Sport-agnostic core ML engine (`src/sports_ml/core/`).

Layout (one level deep; import from the real module, e.g. `sports_ml.core.features.temporal`):

- `contracts.py`, `errors.py`: canonical schemas, the `SportAdapter` protocol, domain errors.
- `features/`: temporal expressions, shrinkage, schedule/travel, rating engines, season parsing.
- `modeling/`: calibration, walk-forward validation, evaluation, model registry, predictor template.
- `market/`: odds math, de-vigging, market edge/line evaluation, The-Odds-API traversal.
- `data/`: raw cache I/O, HTTP retry policy, frame helpers, source health results.
- `watchlist/`: the watched-team store and its prediction orchestration.
- `formatting.py`, `reporting.py`: small Rich/string presentation helpers.

`core` never imports `sports_ml.sports` or `sports_ml.cli`; `features/` and `modeling/` never
import `watchlist/`.
"""
