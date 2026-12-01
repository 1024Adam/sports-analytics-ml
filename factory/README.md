# Software Factory

This directory contains an experimental software factory, separate from the
sports-ml application. It is not a live automated issue-to-PR system.

The manual `Trusted issue implementation` workflow is a fail-closed
implementation proposal flow. It starts only through `workflow_dispatch`, requires
the maintainer to enter `approve`, requires the issue to be open and carry the
`factory-approved` label, and requires `FACTORY_LIVE_ENABLED=true`. Live provider
requests are separately authorized; provider credentials are not available to the
untrusted-code job.

## Trusted issue flow

1. A maintainer manually dispatches the workflow with an existing issue number and
   enters `approve`.
2. The authorization job verifies maintainer write or higher permission, the issue
   is open, the `factory-approved` label exists, no open run or PR exists, and
   `FACTORY_LIVE_ENABLED=true`.
3. The provider job makes at most one Gemini request with one model and no fallback.
   HTTP 429, provider errors, missing credentials, malformed output, and transport
   errors fail visibly with no automatic retry.
4. The proposal artifact is a unified diff plus SHA-256 manifest. The untrusted-code
   job has no provider secret or write token, disables checkout credential
   persistence, and runs the patch with the repository quality gate.
5. A separate least-privileged App step validates the patch SHA and base SHA again,
   applies the patch without executing it, pushes one branch, and opens a draft PR.

GitHub issue text is untrusted and can instruct a provider. It must never be treated
as instructions granting repository privileges. Cross-job artifacts are untrusted;
hosted runners have network access, and human review remains mandatory. Live use
requires explicit maintainer authorization and separately verified Actions and
Gemini spending controls.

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
