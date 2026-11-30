---
name: create-pull-request
description: "Use when: opening, drafting, or publishing a GitHub pull request for the current branch after implementing an issue, including verifying the quality gate, filling the pull request template, linking the issue, and pushing the branch."
argument-hint: "Optional issue number, base branch, or 'draft'..."
user-invocable: true
disable-model-invocation: false
---

# Create Pull Request

## When to Use
- Work on a feature branch is ready for review (`/create-pull-request`), typically after
  [implement-issue](../implement-issue/SKILL.md).

## Procedure

1. **Check state**: `git status`, current branch (must not be `main`), and
   `git log main..HEAD` / `git diff main...HEAD --stat`. Make sure nothing under `data/`,
   `artifacts/`, or secrets is staged, and commit or ask about uncommitted work.
2. **Confirm the gate**: if the quality gate has not passed on the current HEAD, run it
   ([CONTRIBUTING.md](../../../CONTRIBUTING.md#quality-gate)). Do not open a non-draft PR with failures;
   open a draft and say what fails.
3. **Fill the template**: start from [pull_request_template.md](../../pull_request_template.md).
   - Summary: what and why, in the reviewer's terms.
   - `Closes #<n>` for the issue (find it from the branch name or ask). Use `Refs #<n>` if the
     PR only partly resolves it.
   - Changes: grouped by layer. Verification: actual results, not intentions.
   - Checklist: tick only items that are true; write `N/A: <reason>` instead of ticking.
     State the leakage position explicitly, per [leak-free-feature-audit](../leak-free-feature-audit/SKILL.md).
4. **Push and create**: `git push -u origin HEAD`, then
   `gh pr create --base main --title "<title>" --body-file <file>` (add `--draft` when unfinished).
   Keep the body file outside the repository and delete it afterward.
5. **Report** the PR URL and CI status (`gh pr checks`). Do not merge.

## Rules
- Title: imperative, under ~70 characters, matching the issue's intent.
- One concern per PR; flag unrelated changes instead of bundling them.
- Next step: [review-pull-request](../review-pull-request/SKILL.md) or [address-pr-comments](../address-pr-comments/SKILL.md).
