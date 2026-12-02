# Software Factory

This directory contains experimental factory tooling, separate from the sports-ml
application. The retained workflow is a **documentation-only fixture**, not a
general issue implementation agent or a live automated issue-to-PR system.

## Documentation fixture workflow

The manual `Trusted documentation fixture` workflow supports only this exact
synthetic fixture issue; it is not a general issue runner:

Create it using the exact title and complete feature-template-compliant body in
[`fixtures/issue.json`](./fixtures/issue.json). The workflow reads this canonical
definition from the same commit as the workflow and rejects any title or body
deviation. The issue must be open, carry the maintainer-applied
`factory-approved` label, and have no comments. Only a repository admin or
maintainer can dispatch it and enter `approve`; the repository variable
`FACTORY_LIVE_ENABLED` must equal `true`. The workflow rejects an existing
factory branch or PR and checks for queued or in-progress runs for the same
issue. Any deviation stops before provider access.

### Data flow and privilege boundaries

1. The read-only authorization job checks the actor, exact fixture issue, label,
   state, absence of comments, duplicate PR/branch, and queued or active runs; it
   records the base revision.
2. The proposal job checks out that base without persisted credentials and sends
   only the exact synthetic issue, the single synthetic Markdown fixture, the
   implementation and documentation skill guidance, and the PR template to
   Gemini. It makes one Flash-Lite request only: HTTP 429, provider failure,
   missing credentials, or malformed output stops without retry or model switching.
3. The proposal is a plan, one-file Git unified diff (including `diff --git`,
   `---`/`+++`, and one hunk), and manifest. A missing final newline is normalized;
   otherwise malformed output stops before artifact upload. There is no retry or
   model switch. When added lines do not match the fixture, the error reports only
   counts of added, exact-sentence, and blank lines, not untrusted provider content.
   Hashes are passed separately through the workflow job outputs so changing both
   an artifact and its manifest does not bypass validation.
4. The untrusted-code job has read-only contents permission, no provider/repository
   secrets or write token, and checkout credential persistence disabled. It
   revalidates the base, issue, target, patch and plan hashes; applies only the
   target documentation file; installs locked dependencies; and runs the quality
   gate and factory offline tests.
5. A separate job obtains a repository-scoped GitHub App token with contents and
   pull-request write permissions. It independently verifies the same trusted
   hashes and base, applies the documentation diff without executing it, and
   opens one linked PR ready for review. It checks that repository rulesets require
   at least one approval and the required CI check and that the App cannot bypass
   them, then requests squash auto-merge. If the check or request fails, the job
   fails visibly; an already-created PR remains open without confirmed auto-merge.
   GitHub performs the merge only after its current branch requirements are met.

GitHub issue text is untrusted and can instruct a provider. It is accepted only
when it exactly matches the synthetic fixture; comments are rejected, not sent.
Cross-job artifacts remain untrusted; validation reduces risk but does not prove
arbitrary content safe. Hosted runners have network access. Only the fixed,
synthetic fixture issue and document are sent to Gemini. Human review remains
mandatory.

### Setup and live-use restrictions

The workflow requires a `GEMINI_API_KEY` secret, `FACTORY_APP_ID` variable,
`FACTORY_APP_PRIVATE_KEY` secret, and the `FACTORY_LIVE_ENABLED=true` variable.
The installed GitHub App must have only the repository contents-write and
pull-requests-write permissions used by the final job. Before setting the live
flag, a maintainer must confirm the Gemini account remains on the intended free
tier with billing disabled and Actions spending is blocked at the configured
budget. A secret or setting name alone is not evidence that spending is bounded.
Live requests require separate maintainer authorization. Auto-merge must be enabled
in repository settings; maintainers must preserve the required approval and CI
rules after auto-merge is requested. The guard checks repository rulesets only
and stops if it cannot verify the App's bypass status or finds organization rules.

The predecessor investigation in [issue #51](https://github.com/1024Adam/sports-analytics-ml/issues/51)
records maintainer confirmation that Gemini billing was disabled, settings showing
the Free tier and a $0 Actions budget with usage blocked, and an App-authored
synthetic PR that passed required CI and received independent human approval.
These are account/setup-specific observations, not an independent billing audit
or a live test of this workflow. The maintainer confirmed no separate billing audit
or budget-boundary test was required for that prerequisite.

This fixture does not implement arbitrary issues, source-code changes, iterative
tool use, issue creation, or automated review. No live run is considered
validated until a maintainer creates and opts in the exact fixture issue, separately
authorizes the request, and reviews the resulting PR. The [feasibility report](./docs/gemini-free-tier-feasibility.md)
records prior provider evidence and its limitations. The existing synthetic
proposal proof remains disabled and is not evidence of this workflow's live
operation.

The retained proof is a disabled, synthetic proposal workflow with a separate,
deterministic apply job. A one-off Flash-Lite proposal produced a pull request
that passed required CI and received human approval; it was closed without
merging. This does not establish a production factory or end-to-end GH AW
workflow. The [feasibility report](./docs/gemini-free-tier-feasibility.md)
describes the results, safeguards, and outstanding limitations.

## Layout and checks

- [`docs/`](./docs/): evaluation findings and historical evidence.
- [`tests/`](./tests/): offline, deterministic workflow tests.
- [Proposal proof](../.github/workflows/gemini-suggestion-proof.yml): disabled
  GitHub Actions workflow.
- [Factory CI](../.github/workflows/factory-ci.yml): separate, non-required
  checks on pull requests and pushes to `main`. It runs linting, formatting,
  type checking, and offline tests; it requires `jq` and Node.js but does not
  call Gemini or require factory credentials.

Factory CI is independent of the required sports-ml CI. Do not enable the proof
workflow or make live provider requests without explicit authorization.
