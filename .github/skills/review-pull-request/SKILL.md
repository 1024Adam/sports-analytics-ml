---
name: review-pull-request
description: "Use when: reviewing a GitHub pull request (by number or the current branch) for correctness, data leakage, architecture-boundary violations, test quality, and documentation gaps, producing prioritized findings and optionally posting a review."
argument-hint: "Pull request number or URL (defaults to the current branch's PR)..."
user-invocable: true
disable-model-invocation: false
---

# Review Pull Request

## When to Use
- A review of a PR is requested (`/review-pull-request <n>`), or a pre-merge self-review.

## Procedure

1. **Load context**: `gh pr view <n> --comments`, `gh pr diff <n>`, `gh pr checks <n>`, and the
   linked issue (`gh issue view`). Check out the branch locally when you need to run anything.
2. **Check intent**: does the diff meet the issue's scope and acceptance criteria, with nothing
   unrelated mixed in?
3. **Leakage review (mandatory for feature, rating, rolling, prior, split, or calibration changes)**:
   walk the five rules in [leak-free-feature-audit](../leak-free-feature-audit/SKILL.md). Flag
   unsorted or unshifted windows, post-event signals, whole-season priors, unsafe calibration splits,
   and a missing future-mutation invariance test as blocking. For NHL feeds also see
   [nhl-data-integration](../nhl-data-integration/SKILL.md).
4. **Architecture**: boundaries and size limits in [CONTRIBUTING.md](../../../CONTRIBUTING.md) section 1
   (`core` <- `sports/<sport>` <- `cli`, no cross-sport imports, no `if sport ==` in `cli/`, plugin
   registration, shared cache/Parquet helpers). New sports: [onboard-sport-plugin](../onboard-sport-plugin/SKILL.md).
5. **Quality**: type annotations, seeded randomness, offline deterministic tests that would fail
   without the change, no network calls, no `data/` or `artifacts/` files. Confirm CI is green or
   run the [quality gate](../../../CONTRIBUTING.md#quality-gate) when it is not.
6. **Docs**: changed behavior, schemas, or CLI flags must be reflected per
   [update-documentation](../update-documentation/SKILL.md).
7. **Report** findings ordered Blocking, Should fix, Nit. Give `path:line`, the problem, and a
   concrete fix. Report only issues you are confident about; skip pure style that ruff covers.
   Say explicitly when no blocking issues were found.
8. **Post only if asked**: use `gh pr review <n> --comment|--request-changes|--approve --body-file <file>`.
   Never approve with failing checks or unresolved blocking leakage findings, and never merge.

## Rules
- Review the diff, not the author. Verify claims against code and tests rather than the PR text.
- Next step for the author: [address-pr-comments](../address-pr-comments/SKILL.md).
