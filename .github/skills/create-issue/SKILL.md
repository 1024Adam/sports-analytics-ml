---
name: create-issue
description: "Use when: filing, drafting, or refining a GitHub issue for a new feature, enhancement, model improvement, CLI option, refactor, documentation change, or bug report, so the work is scoped, testable, and leakage-aware before implementation begins."
argument-hint: "Describe the feature or bug to turn into a GitHub issue..."
user-invocable: true
disable-model-invocation: false
---

# Create Issue

## When to Use
- The user wants to capture a feature, enhancement, or bug as a tracked issue (`/create-issue <description>`).
- A request is too vague to implement and needs scope and acceptance criteria first.

## Procedure

1. **Classify**: feature/enhancement or bug. Use the matching template:
   [feature](../../ISSUE_TEMPLATE/feature.md) or [bug](../../ISSUE_TEMPLATE/bug.md).
2. **Ground it in the code**: inspect the current implementation and tests before writing scope;
   docs can lag. Check for existing issues first: `gh issue list --search "<keywords>" --state all`.
   Link or comment on a duplicate instead of filing a new one.
3. **Clarify gaps**: ask the user (do not guess) about ambiguous scope, target sport, or trade-offs.
4. **Fill every template section**:
   - Scope: numbered, testable items naming the layer (`core/`, `sports/<sport>/`, `cli/`, docs).
     Respect the boundaries in [CONTRIBUTING.md](../../../CONTRIBUTING.md) section 1.
   - Leakage & data considerations: for any feature, rating, rolling window, prior, split, or
     calibration, state the temporal boundary, cold-start behavior, and what is known pre-event
     (see [leak-free-feature-audit](../leak-free-feature-audit/SKILL.md)). Otherwise write `N/A` and why.
   - Acceptance criteria: observable outcomes; the [quality gate](../../../CONTRIBUTING.md#quality-gate)
     is always implied, so do not restate its commands.
   - Bugs: exact reproduction, expected vs. actual, and a regression-test criterion.
5. **Show the draft and get confirmation** before creating anything.
6. **Create it** with the body saved to a temporary file outside the repo:
   `gh issue create --title "<title>" --body-file <file> --label enhancement|bug`
   (drop `--label` if the label does not exist). Report the issue URL.

## Rules
- Keep titles imperative and under ~70 characters; no implementation detail in the title.
- Put follow-ups under "Out of scope" rather than widening scope.
- Never include secrets, local paths, or pasted private data in an issue.
- Next step: [implement-issue](../implement-issue/SKILL.md).
