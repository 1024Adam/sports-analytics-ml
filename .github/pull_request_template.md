## Summary
<!-- What changed and why. -->

Closes #

## Changes
<!-- Key files or modules touched, grouped by layer (`core/`, `sports/<sport>/`, `cli/`, docs). -->
-

## Verification
<!-- Paste results or state what was not run and why. Commands: CONTRIBUTING.md, "Testing & Quality Gates". -->
- [ ] ruff check, ruff format --check, mypy, and pytest (with coverage gate) pass

## Checklist
- [ ] **Leakage:** temporal boundaries (`.shift(1)` / walk-forward splits) are preserved; a future-mutation invariance test covers any new rolling, rating, prior, or feature module (or N/A: reason)
- [ ] Tests are offline and deterministic
- [ ] Documentation and `README.md` are updated for changed behavior, schemas, or CLI flags (or N/A: reason)
- [ ] No `data/`, `artifacts/`, model binaries, or secrets are staged
