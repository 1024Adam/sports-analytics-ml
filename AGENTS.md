# Agent Guidance

Before changing code, inspect the current implementation and tests; documentation can lag
behind recent refactors.

- Read [CONTRIBUTING.md](./CONTRIBUTING.md) for required architecture, anti-leakage, and
  verification rules.
- Read [docs/architecture.md](./docs/architecture.md) for component boundaries and the
  repository map, then consult the relevant sport or model specification in `docs/`.
- Keep sport-agnostic logic in `src/sports_ml/core/`, sport-specific behavior in
  `src/sports_ml/sports/<sport>/`, and CLI parsing/dispatch in `src/sports_ml/cli/`.
- Preserve strict pre-event feature boundaries and walk-forward validation. Tests must remain
  offline and deterministic.
- Update directly affected documentation when behavior, interfaces, schemas, or workflows
  change. When code and documentation disagree, verify against the implementation and tests,
  then correct the documentation.
- Scope comes from GitHub issues (or a self-contained user request). Follow the
  issue-to-PR workflow in [CONTRIBUTING.md](./CONTRIBUTING.md#5-development-workflow-issue---pr) using
  the skills in `.github/skills/`: `create-issue`, `implement-issue`, `create-pull-request`,
  `review-pull-request`, `address-pr-comments`, and `update-documentation`. Consult
  `leak-free-feature-audit`, `nhl-data-integration`, and `onboard-sport-plugin` for domain rules.
- CLI usage (ingest, train, predict, backtest, score) is documented in
  [docs/operations.md](./docs/operations.md); gate commands live only in CONTRIBUTING.md.
