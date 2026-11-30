---
name: address-pr-comments
description: "Use when: responding to review feedback on a GitHub pull request, including human and Copilot review comments, requested changes, unresolved threads, or failing review-related checks, by fixing or answering each comment and re-running verification."
argument-hint: "Pull request number or URL (defaults to the current branch's PR)..."
user-invocable: true
disable-model-invocation: false
---

# Address PR Comments

## When to Use
- A PR has review comments or requested changes to act on (`/address-pr-comments <n>`).

## Procedure

1. **Collect feedback**: on the PR branch, list review threads and comments.
   `gh pr view <n> --comments` for conversation, and for inline threads
   `gh api repos/{owner}/{repo}/pulls/<n>/comments` (use GraphQL `reviewThreads` to see which are
   resolved). Also check `gh pr checks <n>`.
2. **Triage** each unresolved comment into: fix, answer/clarify, or decline with reasoning.
   Verify the claim against the code before acting; reviewers (including Copilot) can be wrong.
   Ask the user about comments that need a design decision or conflict with the issue's scope.
3. **Fix** with surgical changes, following [implement-issue](../implement-issue/SKILL.md) rules and
   [CONTRIBUTING.md](../../../CONTRIBUTING.md) section 1. A comment touching rolling windows, ratings,
   priors, splits, or calibration must stay consistent with [leak-free-feature-audit](../leak-free-feature-audit/SKILL.md);
   keep or add the future-mutation invariance test.
4. **Test**: add a test when a comment exposes a bug or an untested behavior, then run the
   [quality gate](../../../CONTRIBUTING.md#quality-gate).
5. **Docs**: if the fix changes behavior, schemas, or CLI flags, run
   [update-documentation](../update-documentation/SKILL.md).
6. **Commit and push** to the PR branch as new commits (no force-push or history rewrite unless
   asked). Reference what each commit resolves.
7. **Reply and resolve**: reply to each thread with what changed (commit SHA) or why it was
   declined, and resolve threads you fully addressed. Leave threads awaiting reviewer input open.
   Use `gh api` or `gh pr comment`; do not resolve a thread you only partially handled.
8. **Summarize** for the user: addressed, declined (with reasons), still open, and gate results.
   Request re-review only if asked.

## Rules
- Never dismiss a leakage or correctness comment without evidence (a test or a code reference).
- Keep unrelated cleanups out; note them for a new issue via [create-issue](../create-issue/SKILL.md).
