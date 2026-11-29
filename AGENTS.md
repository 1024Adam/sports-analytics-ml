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
- A maintained `docs/roadmap.md` is not currently present. Do not infer milestone scope or
  completion status from old references; use a roadmap only if one is added or the user provides
  a specific milestone definition.
