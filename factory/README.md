# Software Factory

This directory contains an experimental software factory, separate from the
sports-ml application. It is not a live automated issue-to-PR system.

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
