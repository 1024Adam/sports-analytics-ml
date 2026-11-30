# Free-Tier Agentic Factory Feasibility

Issue 46 is a prerequisite evaluation, not an authorization to enable autonomous
production orchestration. This repository may remain a normal pull-request
repository until every prerequisite below is verified.

## Verified repository state

As of 2026-11-30:

- The repository is public and owned by a personal account.
- GitHub Actions is enabled.
- `.github/workflows/ci.yml` runs on pushes and pull requests to `main`.
- `main` has no branch protection rule or required status check.
- Repository auto-merge is disabled.
- `gh-aw` v0.62.4 is available for workflow authoring and local validation.
- No Copilot Agentic Workflow was added and no Copilot request was sent.

## Authentication and spend blocker

GitHub's Agentic Workflows documentation says a built-in `GITHUB_TOKEN` must be
billed through an organization-owned Copilot plan. It is not the free personal
`GITHUB_TOKEN` path. In a personally-owned repository, use a
`COPILOT_GITHUB_TOKEN` fine-grained personal access token. Such requests use the
token owner's Copilot seat entitlements.

This repository does not have an organization cost center, organization Copilot
budget, or organization billing policy that can provide a reliable zero-spend
ceiling. A repository-level workflow therefore cannot be considered a proven
free-only path. No workflow should be enabled until the maintainer has:

1. Verified the personal account's Copilot plan and available allowance.
2. Recorded whether a PAT is required and which account owns it.
3. Confirmed the model and entitlement are visible to the runner.
4. Established a reliable zero-paid-spend control outside the workflow.
5. Defined an entitlement-exhaustion and API-limit stop that fails visibly.

The absence of a reliable control is a blocker. Do not substitute a paid API,
credit card, metered organization seat, or another provider.

## Non-destructive proof procedure

Before the factory is enabled:

1. Run `.github/scripts/verify-free-tier-factory.sh` on a maintainer workstation.
   It is read-only and must print `BLOCKED` while branch protection or a
   zero-spend control is absent.
2. Configure `main` branch protection in the maintainer's GitHub settings:
   require pull requests, require at least one approval, require the CI job
   named `quality-gate`, restrict approvals by the intended identity, and retain
   admin enforcement.
3. Enable the maintainer-approved Copilot entitlement test with
   `workflow_dispatch` only. Give the workflow no write permission until the
   read-only request is verified.
4. Use an explicit, visible prompt to ask Copilot to report the repository skill
   directory and confirm that it can read a repository skill, without modifying
   files or creating remote objects.
5. Capture the runner/credit attribution and an entitlement-exhaustion result.
   Any paid spend, ambiguous billing, missing attribution, or silent exhaustion
   stops the procedure.

A dedicated bot identity is still required for a distinct pull request author.
The bot must not share the human maintainer identity used for approval.

## Pull-request and CI proof

After branch protection exists:

1. Create a throwaway branch and open a documentation-only test pull request
   from the bot identity.
2. Verify that the `quality-gate` check runs on the pull request event and
   completes before approval.
3. Have the human maintainer approve as a separate identity. It must satisfy
   branch protection; a bot-created approval must not count.
4. Verify merge behavior. Auto-merge is disabled today and may be enabled only
   after required review and required CI are configured. Never use an
   administrator bypass or protection override for this test.
5. Close or merge the test PR according to the maintainer's normal policy and
   record the PR, workflow-run, reviewer, and credit-attribution URLs.

## Safe limits and stop procedure

- Default every workflow to read-only permissions.
- Grant write permissions only to an explicitly maintainer-opted-in workflow.
- Use `workflow_dispatch` or a narrowly scoped maintainer event initially.
- Do not run agentic workflows for pull requests from forks.
- Stop before a request if entitlement state or billing state is unknown.
- Treat entitlement exhaustion, credit-limit errors, authentication failures,
   and ambiguous attribution as hard failures.
- Disable the workflow and remove its repository secret immediately if any
   paid-spend signal is observed.
- Subsequent factory issues remain blocked until this document has concrete
   evidence replacing every blocker and `BLOCKED` result.

## Setup and removal

There is currently no setup that enables Copilot spending. If a future
maintainer opts in, add the secret and workflow explicitly, document the
approved identity, and keep the workflow source and lock file reviewable.

To stop:

1. Disable the workflow in GitHub Actions.
2. Remove `COPILOT_GITHUB_TOKEN` if it was configured.
3. Remove or revoke the fine-grained PAT.
4. Remove the workflow files and close test PRs.
5. Restore branch-protection settings if they were changed only for the test.
