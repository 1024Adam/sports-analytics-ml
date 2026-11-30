---
name: implement-issue
description: "Use when: implementing a GitHub issue (by number or URL) or a self-contained feature, enhancement, bug fix, or refactor request end to end: branching, coding to the issue's acceptance criteria, offline and anti-leakage tests, quality gate, and documentation sync."
argument-hint: "Issue number or URL (or a self-contained description) to implement..."
user-invocable: true
disable-model-invocation: false
---

# Implement Issue

## When to Use
- `/implement-issue <number>` or a request to build, fix, or refactor something described in an issue.
- Without an issue, proceed only on a self-contained description; ask if scope or acceptance is unclear.
  The issue is the source of scope; do not infer it from old plans or stale docs.

## Procedure

1. **Load scope**: `gh issue view <n> --comments`. Turn each scope item and acceptance criterion into
   a todo. Stop and ask if criteria are missing or contradictory.
2. **Branch**: from an up-to-date `main`, create `issue-<n>-<short-slug>`. Never commit to `main`.
3. **Read before writing**: inspect current code and tests, then [docs/architecture.md](../../../docs/architecture.md)
   and the relevant sport spec in `docs/`. Code wins over stale docs.
4. **Implement incrementally**, following [CONTRIBUTING.md](../../../CONTRIBUTING.md) section 1:
   - Sport-agnostic code in `src/sports_ml/core/`; sport behavior in `src/sports_ml/sports/<sport>/`
     behind `SportPlugin`; CLI only parses and dispatches via `get_plugin(sport)` (no `if sport ==`).
   - Full type annotations, `RANDOM_SEED` from `src/sports_ml/config.py`, shared cache/Parquet helpers.
   - New sport: follow [onboard-sport-plugin](../onboard-sport-plugin/SKILL.md). NHL ingestion or
     fixtures: use [nhl-data-integration](../nhl-data-integration/SKILL.md).
5. **Enforce the leakage checklist** for any rating, rolling window, prior, split, calibration, or
   feature change: apply the five rules in [leak-free-feature-audit](../leak-free-feature-audit/SKILL.md)
   and add its future-mutation invariance test. Any exception to a rule must be stated in the PR.
6. **Test**: offline, deterministic tests mirrored under `tests/` (core, cli, sports, architecture).
   Add tests only for behavior this issue introduces or fixes, including a regression test for bugs.
7. **Gate**: run the [quality gate](../../../CONTRIBUTING.md#quality-gate) and fix every failure.
   Report anything unrun or failing instead of claiming completion.
8. **Docs**: run [update-documentation](../update-documentation/SKILL.md) for behavior, interface,
   schema, CLI, or workflow changes (operational CLI usage lives in [docs/operations.md](../../../docs/operations.md)).
9. **Hand off**: summarize changes, verification, and open questions, then use
   [create-pull-request](../create-pull-request/SKILL.md). Commit in logical chunks; never stage
   `data/`, `artifacts/`, or secrets.

## Rules
- Surgical changes only; do not fix unrelated pre-existing problems (note them for a new issue).
- If implementation reveals a design flaw or blocker, stop and explain it with a concrete proposal.
