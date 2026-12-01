# Contributing to Sports Analytics ML (`sports-analytics-ml`)

Thank you for contributing to `sports-analytics-ml`! Because this platform models chronological sports outcomes and player projections, all contributions must adhere to strict architectural, anti-leakage, and verification invariants.

---

## 1. Core Architectural & Anti-Leakage Invariants

Every feature, rating system, or model update **must** guarantee zero future data leakage:

1. **Strict Left-Closed Temporal Windows (`.shift(1)`)**
   - For any event occurring at `(start_time_utc, event_seq, event_id)` at timestamp $T$, only completed events with timestamp strictly $< T$ may contribute to pre-game features.
   - Always use the core rolling/exposure utilities in [`src/sports_ml/core/features/temporal.py`](./src/sports_ml/core/features/temporal.py) rather than ad-hoc rolling expressions that risk including the current game row.
2. **Walk-Forward Chronological Validation Only**
   - **Never** use random `train_test_split` or standardshuffled $K$-fold cross-validation on time-series sports data.
   - All model training, hyperparameter tuning, and probability calibration (Platt scaling, isotonic regression, temperature scaling) must fit strictly on historical folds via [`src/sports_ml/core/modeling/validation.py`](./src/sports_ml/core/modeling/validation.py).
3. **Cold-Start & Season-Boundary Priors**
   - New features must explicitly handle games $1\text{--}10$ of a season (or newly promoted clubs in soccer) using Bayesian shrinkage toward prior-season baselines or league-average priors.
4. **Realistic Pre-Game Information Boundary**
   - Never use post-game box-score actuals (e.g., actual Time on Ice, actual starting goalie after puck drop, or post-match injury status) as pre-game model inputs.
5. **Core vs. Sport-Plugin Separation**
   - Sport-agnostic engines (`contracts.py`, `features/temporal.py`, `features/ratings.py`, `features/schedule.py`, `modeling/validation.py`, `modeling/calibration.py`, `modeling/evaluation.py`, `data/cache.py`) belong in [`src/sports_ml/core/`](./src/sports_ml/core/), in the subpackage matching their purpose (`features/`, `modeling/`, `market/`, `data/`, `watchlist/`). `core/` never imports `sports` or `cli`, and `core/__init__.py` re-exports nothing: import the real module.
   - Sport-specific ingestion, schemas, features, and two-stage predictors belong in [`src/sports_ml/sports/<sport>/`](./src/sports_ml/sports/). Each sport exposes one `SportPlugin` (`plugin.py`, protocol in `sports/plugin.py`) with per-sport orchestration in `service.py`; adding a sport is a new `sports/<sport>/` package plus one entry in `BUILTIN_SPORTS` in `sports/registry.py`. One sport never imports another sport, and `sports` never imports `cli`.
   - CLI commands live in [`src/sports_ml/cli/commands/`](./src/sports_ml/cli/commands/) and only parse options and dispatch through `get_plugin(sport)`; never add `if sport == ...` branches there. `tests/architecture/` enforces these import boundaries plus the size limits (functions <= 120 lines, non-constant modules <= 700 lines). See [`docs/architecture.md`](./docs/architecture.md) §4.3-4.4.
   - All raw disk caches (`data/raw/`) must use the shared Gzip helpers in [`src/sports_ml/core/data/cache.py`](./src/sports_ml/core/data/cache.py) (`*.csv.gz` / `*.json.gz` with legacy uncompressed fallback), and Silver/Gold Parquet writes must use `compression="zstd"`. Silver/Gold writes go through [`core/data/tables.py`](./src/sports_ml/core/data/tables.py) (`write_parquet_atomic`, `locked_table_update`, `write_gold_tables`) so overlapping invocations never lose updates or read torn files.
   - Local timing baselines come from [`benchmarks/baseline.py`](./benchmarks/baseline.py), which runs each command against a fresh copy of the lakehouse; see [`docs/features/parallel-workflows.md`](./docs/features/parallel-workflows.md).

---

## 2. Development Setup

Prerequisites: **Python 3.11+** and [**`uv`**](https://docs.astral.sh/uv/).

```bash
# Clone the repository and sync all development dependencies
uv sync --dev
```

---

## 3. Testing & Quality Gates
<a id="quality-gate"></a>

This section is the single source of truth for the gate commands; skills and docs link here instead of repeating them. The required sports-ml check runs in `.github/workflows/ci.yml`. Before opening a PR, run the applicable local verification suite:

```bash
# 1. Linting & import sorting
uv run ruff check . --extend-exclude factory

# 2. Code formatting check
uv run ruff format --check . --extend-exclude factory

# 3. Strict static type checking
uv run mypy src tests

# 4. Offline deterministic test suite with the coverage gate
uv run pytest --cov=sports_ml --cov-fail-under=90
```

Or as one command: `uv run ruff check . --extend-exclude factory && uv run ruff format --check . --extend-exclude factory && uv run mypy src tests && uv run pytest --cov=sports_ml --cov-fail-under=90`.

Factory changes have a separate, non-required `.github/workflows/factory-ci.yml` check.
It runs on PRs and pushes to `main`, makes no provider calls, and requires `jq` and
Node.js for the offline workflow tests. For factory changes also run:

```bash
uv run ruff check factory
uv run ruff format --check factory
uv run mypy factory/tests
uv run pytest factory/tests
```

### Test Suite Rules
- **100% Offline & Deterministic**: Unit and integration tests in `tests/` and `factory/tests/` must **never** make live network calls to external APIs. Mock HTTP transports (`httpx.MockTransport`) or use local fixtures.
- **Future-Mutation Invariance**: When adding a new rolling or rating feature, add or extend an anti-leakage test verifying that mutating box-score statistics of games at $t \ge T$ produces **bit-identical** pre-game feature values at timestamp $T$.

---

## 4. Pull Request Checklist

When submitting a pull request, verify:
- [ ] Temporal boundaries (`.shift(1)` / walk-forward splits) are preserved with zero future leakage.
- [ ] The [quality gate](#quality-gate) passes cleanly.
- [ ] No raw cached datasets (`data/`), local model binaries (`artifacts/`), or secrets are staged for commit.
- [ ] Relevant design documentation in [`docs/`](./docs/) and [`README.md`](./README.md) is updated if schemas, features, or CLI flags changed.

---

## 5. Development Workflow (Issue -> PR)

Work is tracked in GitHub issues and delivered through pull requests. Use the templates in [`.github/ISSUE_TEMPLATE/`](./.github/ISSUE_TEMPLATE/) and [`.github/pull_request_template.md`](./.github/pull_request_template.md). Copilot skills in [`.github/skills/`](./.github/skills/) automate each step:

| Step | Skill |
| --- | --- |
| File a feature or bug issue | `create-issue` |
| Implement an issue on a branch | `implement-issue` |
| Open the pull request | `create-pull-request` |
| Review a pull request | `review-pull-request` |
| Resolve review feedback | `address-pr-comments` |
| Sync documentation | `update-documentation` |

Domain references used by those skills: `leak-free-feature-audit` (leakage checklist), `nhl-data-integration`, and `onboard-sport-plugin`. Operational CLI usage (ingest, train, predict, backtest, score) lives in [`docs/operations.md`](./docs/operations.md).
