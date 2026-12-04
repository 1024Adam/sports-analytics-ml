# Software Factory

This directory contains experimental factory tooling, separate from the sports-ml
application. The manual workflow turns the oldest eligible approved issue into a
pull request. It is an experiment, not a validated production agent.

## Issue-to-PR workflow

The manual `Factory: Implement Issue` workflow
([`issue-code-automation.yml`](../.github/workflows/issue-code-automation.yml))
takes two inputs, `issue_number` (optional) and `model` (a dropdown, default `auto`).
Manually dispatching it from `main` as a maintainer is the authorization for up to six
provider requests with `auto` (three per pass) or exactly two with a chosen model.

- **Blank:** it selects the **oldest open issue labeled `factory-approved`** that is
  eligible. If no issue is eligible, the run succeeds, makes no provider request, and
  says so in its summary.
- **An issue number:** it implements that issue and nothing else. The issue must meet
  every eligibility rule below, including the `factory-approved` label, because an
  explicit request does not waive approval. If it is not eligible, or already has a
  `factory/issue-<number>` branch or pull request, the run fails with the reason and
  makes no provider request. The input must be a positive integer of at most nine
  digits.

### Eligibility

An issue is skipped, not failed, unless all of these hold:

- It is open, is an issue (not a pull request), and carries `factory-approved`.
- Its author has admin or maintain permission. Comments are ignored: only the title
  and body are sent to the provider.
- Its title is a single line and its body is at most 20,000 bytes.
- It has no existing `factory/issue-<number>` branch or pull request in any state.
- Its body contains exactly one `## Factory targets` section: a bullet list of one
  or more backticked paths, and nothing else in the section. There is no limit on the
  number of targets (the 20,000-byte body limit, the prompt limit and the model's
  output limit bound it in practice). A target is a `.py` file under `src/` or
  `tests/`, or a workflow file `.github/workflows/<name>.yml` or `.yaml`, without
  `..`, hidden or `__pycache__` segments. The factory's own workflow
  (`issue-code-automation.yml`) can never be a target. Each target is a new file or an
  existing regular file of at most 50,000 bytes; symlinks are rejected.
- Optionally, one `## Factory context` section in the same list format names
  **read-only** files that are sent to the model but never written: `.py` files under
  `src/` or `tests/`, workflow files, and `.md` files under `docs/`. Each must exist,
  be a regular file of at most 100,000 bytes, and not repeat a target. Use it to show
  the model the interfaces and layouts it must follow. Context files count against the
  300,000-byte prompt limit.

```markdown
## Factory targets
- `src/sports_ml/core/market/fractional_odds.py`
- `tests/core/market/test_fractional_odds.py`

## Factory context
- `src/sports_ml/core/market/odds_conversion.py`
```

The workflow records a digest of the normalized title and body when it selects the
issue. The proposal and pull request jobs each re-fetch the issue and stop if it
changed, lost eligibility, or gained a factory branch or PR.

### Data flow and privilege boundaries

1. **Authorize** (read-only token): checks the actor, `FACTORY_LIVE_ENABLED`,
   that the run is on current `main`, then selects the issue.
2. **Plan** (provider key, read-only token): re-verifies the issue, then makes a
   code pass and a documentation pass. With `model: auto`, each pass makes up to three
   requests, `gemini-4-hydrogen`, then `gemini-3.8-flash`, then
   `gemini-3.5-flash-lite`. It falls back only after HTTP 503 without a reported
   quota or authentication error, with delays of 12 and 24 seconds.
   Choosing a specific model (`gemini-4-hydrogen`, `gemini-3.8-flash` or
   `gemini-3.5-flash-lite`) uses only that model for both passes with **no fallback**:
   an HTTP 503 stops a code pass, and fails a documentation pass softly. The choice is
   checked against the same list in the workflow dropdown, the command line and the
   code. HTTP 429,
   network failures, other provider errors, and malformed proposals stop the run.
   The prompt contains the issue text, the list of targets, the complete current
   contents of existing target files, any read-only context files, and repository guidance read from the base
   revision: `CONTRIBUTING.md` sections 1 (architecture and anti-leakage invariants)
   and 3 (testing and quality gates), steps 4 to 6 of the `implement-issue` skill, and
   the `leak-free-feature-audit` skill when a target path looks feature, rating,
   rolling, prior, split or calibration related. The prompt tells the model to ignore
   any instruction in that guidance to run commands, branch or open PRs. If a guidance
   file is missing or no longer has the expected headings or steps, the run stops
   before any provider request. No other repository source, raw diagnostics, or
   secrets other than the provider credential are sent.
   The model returns the complete new contents of every target.

   The **documentation pass** then runs, so documentation is updated with the code.
   Its prompt contains the issue, a unified diff of the proposed code, the
   `update-documentation` skill, and the current contents of a fixed set of candidate
   files: `README.md`, `docs/operations.md`, `docs/architecture.md`, and
   `docs/<sport>-data-and-features.md` when a target is under `sports/<sport>/`
   (each at most 100,000 bytes). The model returns a short summary and exact
   find-and-replace edits, not whole files; each `find` must occur exactly once, at most
   20 edits are allowed, and edits to any other file are rejected. An empty edit list
   means no documentation change is needed. The documentation pass fails softly: if its
   request or edits are invalid, the code proposal is kept, no documentation is
   changed, and the PR says documentation was **not** updated and must be reviewed
   by hand. The checklist item in the PR records which of the three outcomes
   (updated, none needed, failed) applied.
3. **Format** (no credentials): verifies the proposal against the base revision and
   the issue digest, writes the targets and documentation edits, and applies `ruff check --fix
   --no-unsafe-fixes` and `ruff format` to those files on the runner. The job has no
   credentials, and Ruff parses the files without executing them. If any file has
   invalid syntax, formatting is skipped; workflow and other non-Python targets are
   not formatted, and a run with no Python targets reports that Ruff was not run.
   Non-fixable
   lint does not block the PR and is reported in the PR. The formatted files
   are bound to a new digest. No tests, type checks or other validation run here.
4. **Create PR** (App token): re-verifies the issue, artifact and base without
   executing the proposed code, commits only the changed targets and documentation files to `factory/issue-<n>`, and
   opens a ready-for-review (not draft) PR that closes the issue. It never requests
   auto-merge; the required CI check and one human approval still gate the merge.

Issue text is untrusted and can instruct the provider. The author, digest and
target restrictions reduce that risk; they do not make the proposal
safe. Proposals can modify existing source and tests (including weakening tests),
so human review is required.

### Required PR CI

Required PR CI is the only validation. Factory PRs run the same required
[`ci.yml`](../.github/workflows/ci.yml) job as any other PR (Ruff, format check, mypy,
and pytest with the coverage gate) directly on the GitHub-hosted runner; factory
tests run separately in factory CI. There is no container. The job uses a read-only
`contents` token, does not persist checkout credentials, references no secrets, and
disables the `uv` cache for `factory/issue-*` branches, so the proposed code can run
only on a throwaway runner with network access. Do not move this workflow to
`pull_request_target` or add secrets or OIDC to it without restoring isolation.
A successful factory run means only that a PR was opened, not that its code
passed CI. Remediation of failures and review comments is not implemented here; see
[#53](https://github.com/1024Adam/sports-analytics-ml/issues/53).

The workflow and its PR-triggered CI have not been verified live in this
generalized form. If pushing succeeds but PR creation fails, the factory branch may
remain and the issue is skipped until a maintainer investigates.

## Setup and live-use restrictions

The workflow requires a `GEMINI_API_KEY` secret, `FACTORY_APP_ID` variable,
`FACTORY_APP_PRIVATE_KEY` secret, and the `FACTORY_LIVE_ENABLED=true` variable.
The installed GitHub App needs repository contents-write and pull-requests-write
permissions, plus **workflows-write** so it can push workflow changes; the final job
requests the workflows permission only when a target is a workflow file. Before setting the live
flag, a maintainer must confirm the Gemini account remains on the intended free
tier with billing disabled and Actions spending is blocked at the configured
budget. A secret or setting name alone is not evidence that spending is bounded.
Live requests require separate maintainer authorization. Only a repository admin
or maintainer can dispatch the workflow. Runs are serialized by one concurrency
group, so a second dispatch waits and then skips issues the first run claimed.

The predecessor investigation in [issue #51](https://github.com/1024Adam/sports-analytics-ml/issues/51)
records maintainer confirmation that Gemini billing was disabled, settings showing
the Free tier and a $0 Actions budget with usage blocked, and an App-authored
synthetic PR that passed required CI and received independent human approval.
These are account/setup-specific observations, not an independent billing audit
or a live test of this workflow. The [feasibility report](./docs/gemini-free-tier-feasibility.md)
records prior provider evidence and its limitations; the earlier fixture proofs it
describes were removed. Fallback availability and coding quality have not been
verified live.

### Workflow targets

Workflow files can be targets, which raises the stakes: a pull request from a branch
in this repository runs its own modified workflows automatically, before any human
review, and same-repository pull requests can read repository secrets. The factory
therefore rejects, in both the plan job and the credential-bearing PR job, any
workflow proposal that contains more occurrences than the current file of `secrets`,
`write` permissions, `pull_request_target`, `workflow_run`, `id-token`,
`self-hosted` or `environment:` (a new workflow file may contain none), that contains
tabs, or that lacks top-level `on:` and `jobs:`. These are text checks, not a
sandbox: they do not detect every risky change (for example a new third-party action
or weakened required checks), and the factory does not parse YAML. A modified
required CI workflow runs on the pull request that modifies it, so reviewers must
read the diff rather than trust a green check.

Recommended hardening, not done by this repository's code: move `GEMINI_API_KEY`,
`FACTORY_APP_ID` and `FACTORY_APP_PRIVATE_KEY` into a protected GitHub environment
limited to `main` and reference it from the factory workflow, so a workflow on a
factory branch cannot read them.

## Layout and checks

- [`docs/`](./docs/): evaluation findings and historical evidence.
- [`tests/`](./tests/): offline, deterministic workflow tests.
- [`issue_source.py`](./issue_source.py): issue selection and verification.
- [`code_automation.py`](./code_automation.py): proposal, artifact binding and PR body.
- [`code_format.py`](./code_format.py): safe Ruff fixes and formatting of the proposal.
- [`provider.py`](./provider.py): bounded provider requests and digests.
- [Factory CI](../.github/workflows/factory-ci.yml): separate, non-required
  checks on pull requests and pushes to `main`. It runs linting, formatting,
  type checking, and offline tests; it requires Node.js but does not
  call Gemini or require factory credentials.

Factory CI is independent of the required sports-ml CI. Do not make live provider
requests without explicit authorization.
