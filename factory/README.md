# Software Factory

This directory contains experimental factory tooling, separate from the sports-ml
application. The retained workflows are narrowly scoped proofs, not a general
issue implementation agent.

## Source-free code proof

The manual `Trusted source-free issue proof` workflow accepts only issue #75,
whose exact approved text is recorded in [`fixtures/code-issue.md`](./fixtures/code-issue.md).
It requires the same maintainer authorization, live flag, opt-in label, spending
controls, and App settings as the documentation fixture. The issue must be open,
without comments, and have no existing factory branch or PR. This proof accepts
only two previously nonexistent files: the specified odds-conversion module and
its test. It sends the issue text and fixed instructions to Gemini, not repository
source, tests, documentation, raw diagnostics, or secrets other than the provider
credential. A dispatch authorizes up to three requests: `gemini-4-hydrogen`, then
`gemini-3.8-flash`, then `gemini-3.5-flash-lite`, switching only after HTTP 503
without a reported quota or authentication error. The delays before the second
and third requests are 12 and 24 seconds. HTTP 429, network failures, other provider
errors, invalid proposals, and infrastructure failures stop the run; there is no
automatic regeneration after validation failures. Fallback availability and coding
quality have not been verified live for this workflow.

The untrusted response is bounded, validated against the exact file list, and
bound to the base revision by a hash. A separate, credential-free job prepares
dependencies before materializing the proposal and applies Ruff's safe lint fixes
and formatting in a network-disabled container. Non-fixable lint issues do not block
draft creation and are reported in the PR. If either file has invalid syntax,
formatting is skipped and the unchanged files proceed; the PR states the outcome.
The formatted files are repackaged and bound to a new digest. A separate privileged
job independently verifies that artifact and base and adds only the approved files
without executing them. It opens a draft PR without running the quality gate and never
requests auto-merge. A successful factory run means only that the draft was created,
not that the code passed CI. Formatting infrastructure failures stop the run; if
pushing succeeds but PR creation fails, the branch may remain and the duplicate
guard blocks another run, so a maintainer must investigate.

The required PR CI job runs generated code and an independent acceptance check in a
network-disabled, non-root container with a read-only checkout and virtual environment.
The earlier `factory/issue-66` and `factory/issue-71` branches retain their isolated
gates and corresponding acceptance checks. The container has no runner credentials
or Docker socket, but shares the host kernel. Isolation and tests do not prove code
safe; reviewers must inspect the code and CI output. The factory CI job does not
execute the generated files. Remediation is not implemented by this workflow; see
[#53](https://github.com/1024Adam/sports-analytics-ml/issues/53).
The prior reusable validation and regeneration workflows are retained but are not
called by this proof.

The draft-first flow and its PR-triggered CI have not yet been verified live.
The isolation requires Docker and network
access during trusted image/dependency setup; generated code is run only after
the container is started with networking disabled. The image build downloads a
digest-pinned base image, Debian packages, and a checksum-verified jq binary.
Maintainers must confirm these dependencies and Actions usage remain within the
intended zero-spend setup before authorizing a live proof.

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
