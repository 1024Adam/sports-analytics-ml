# Gemini Free-Tier Agentic Workflows Feasibility

**Issue:** [#51](https://github.com/1024Adam/sports-analytics-ml/issues/51)
**Status as of December 1, 2026:** Hydrogen succeeded through both the direct API and
Agentic Workflows, and demonstrated imported skill comprehension. Test PR creation is
blocked by the generated Gemini CLI command policy. The proof workflow is disabled.

## Result

Google documents `gemini-3.8-flash` as a stable Gemini API model with free-of-charge
standard input and output tokens on the Free tier. This establishes that a free-eligible
model exists, not that every account, region, or project has the same quota. The maintainer
confirmed that the selected Google project is on the Free tier with billing disabled,
added `GEMINI_API_KEY` as a repository Actions secret, and explicitly authorized the
synthetic API tests and non-destructive test-PR workflows. Before the Hydrogen workflow
run, the maintainer reconfirmed billing was disabled. Only the secret's name and timestamp
were verified; its value was not accessed.

A subsequent authorized [direct API test](https://github.com/1024Adam/sports-analytics-ml/actions/runs/46563790399)
used `gemini-4-hydrogen`, which Google documents as stable and free for standard input
and output on the Free tier. One `generateContent` request containing only synthetic text
returned HTTP 200 and the expected text, `Hydrogen synthetic proof OK`. The API reported
42 prompt tokens, 5 response tokens, 51 thinking tokens, and 98 total tokens. The test
used no repository checkout, tools, or automatic retries; its temporary workflow was
disabled and removed after the run. This direct test did not exercise GH AW, skill
behavior, PR creation, or CI.

The initial Flash proof workflow compiled and passed actionlint, then ran as
[Actions run 46560669270](https://github.com/1024Adam/sports-analytics-ml/actions/runs/46560669270).
GH AW validated that the `GEMINI_API_KEY` secret was present, and Gemini CLI initialized
with `gemini-3.8-flash`. The API returned repeated `503 UNAVAILABLE` responses stating the
model was experiencing high demand. The CLI logged nine retries before ending with
`TypeError: fetch failed`; GH AW recorded zero input/output tokens. The safe-output and
conclusion jobs failed because there was no model output. No issue or test PR was
created; only the run's standard logs and artifacts were uploaded. The workflow was
manually disabled after this run. The maintainer subsequently reported 22 requests in
AI Studio; nine numbered retry messages do not establish the total provider request
count. Provider billing was not independently checked.

After renewed authorization and confirmation that billing was disabled, the workflow
was switched to Hydrogen and executed once as
[Actions run 46564537644](https://github.com/1024Adam/sports-analytics-ml/actions/runs/46564537644).
The agent successfully responded and identified the imported skill as `create-issue`,
including its requirement to show a draft and obtain confirmation before creating an
issue. Gemini CLI reported 78,167 total tokens, three tool calls, and a successful process
exit; these CLI statistics are not independently verified provider billing. A transient
fetch error was retried during the run.

The workflow did not create a PR: `safeoutputs --help` and `git branch -a` were denied by
the tool policy, while `git status` succeeded. The generated `tools.core` list contains
`run_shell_command(safeoutputs:*)` and `run_shell_command(git branch:*)`; these did not
permit the corresponding commands in this run. Gemini CLI documents command-prefix
matching, for example `run_shell_command(git)`. The model reported the unavailable
safe-output transport and stopped without modifying repository files. GH AW ingested
that report as `report_incomplete`; its handler was deliberately disabled to prevent
issue creation, so the safe-output and conclusion jobs visibly failed. No test PR was
created, and the workflow was manually disabled again.

The next prerequisite is an engine-compatible command allowlist for the safe-output CLI
and necessary Git operations, validated offline without broadening GitHub permissions
or the output path restriction. A further provider run needs separate maintainer
authorization. PR author identity, human approval eligibility, and required CI triggering
for an agent-created PR remain untested; no human review approval is needed yet.

The workflow imports the public `create-issue` skill as prompt context, disables GitHub
tools and AI threat detection, and limits safe output to one synthetic text-file PR. The
prompt tells the model not to inspect repository files beyond the imported skill, but the
checked-out repository is available in the runtime; this is not a hard filesystem
isolation boundary. This deliberately narrow proof is not a production-ready workflow or
a general security guarantee.

## Findings

| Area | Finding | Verification |
| --- | --- | --- |
| Model and quota | `gemini-3.8-flash` and `gemini-4-hydrogen` are stable models with free standard text-token pricing. The direct Hydrogen request succeeded with this key; project quotas are account-dependent and may change. The maintainer reports the selected project is Free tier with billing disabled; its live quota and billing attachment have not been independently checked. | [Flash model and pricing](https://aistudio.google.com/docs/models/gemini-3.8-flash), [Hydrogen model and pricing](https://aistudio.google.com/docs/models/gemini-4-hydrogen), [billing](https://aistudio.google.com/docs/billing), [rate limits](https://aistudio.google.com/docs/rate-limits). |
| Agentic Workflows engine | The Gemini CLI engine accepts `GEMINI_API_KEY` and exact model IDs. The engine is deprecated but remains supported; there is no published removal date. The compiled proof pins its actions and container images. | [Gemini engine reference](https://github.github.com/gh-aw/reference/engines/gemini/). |
| Repository skills | Repository skills live under `.github/skills/`, not Gemini CLI's workspace skill directories (`.gemini/skills/` or `.agents/skills/`). The proof imports `.github/skills/create-issue/SKILL.md` as prompt context. Hydrogen correctly identified the skill and its draft/confirmation rule in the workflow run. This demonstrates prompt-context availability and comprehension, not native discovery or general compliance with every skill procedure. | [Hydrogen workflow run](https://github.com/1024Adam/sports-analytics-ml/actions/runs/46564537644), [Gemini CLI skills](https://github.com/google-gemini/gemini-cli/blob/main/docs/cli/skills.md), [Agentic Workflows imports](https://github.github.com/gh-aw/reference/imports/). |
| Gemini API spend and data | The maintainer reports a Free-tier project with Cloud Billing disabled. The direct Hydrogen test used a free-eligible model and reported 98 total tokens; provider-side billing was not independently checked. The separate Flash GH AW run failed with repeated 503 errors and reported zero tokens. Free-tier Gemini prompts and responses may be used by Google to improve its products, and human reviewers may process them. The GH AW workflow imports the public `create-issue` skill and asks the model not to inspect other repository files, but repository access is not technically isolated to that skill. | [Billing and project tiers](https://aistudio.google.com/docs/billing), [Gemini API terms](https://aistudio.google.com/docs/terms). |
| Runtime dependencies and permissions | The GH AW v1.2.2 compiler generated the workflow lock. Actions are pinned to commit SHAs and container images to digests. Workflow permissions are empty by default; only the safe-output and conclusion jobs receive `contents:write` and `pull-requests:write`. Issue/reporting outputs are disabled, and the compiled workflow has no `issues:write` permission. | Compiled `.github/workflows/gemini-free-tier-proof.lock.yml`; validated with `gh aw compile --strict --approve --actionlint --models --validate`. |
| GitHub Actions spend | Standard GitHub-hosted runner usage is free for public repositories. The workflow uses standard runners and does not configure paid external services or artifact retention. | [GitHub Actions billing](https://docs.github.com/en/billing/concepts/product-billing/github-actions). |
| Threat detection | GH AW's Gemini engine may otherwise fall back to Copilot for threat detection. The proof disables AI threat detection to avoid that separate provider call. This removes AI analysis and is acceptable only for the tightly constrained synthetic test; it is not evidence that a production workflow can safely disable detection. | [Gemini engine reference](https://github.github.com/gh-aw/reference/engines/gemini/), [threat detection](https://github.github.com/gh-aw/reference/threat-detection/). |
| Repository protection and CI | The active `main` ruleset requires one approval and the `Lint, Type Check & Offline Tests` status check. Hydrogen inference and skill comprehension succeeded, but command-policy denials prevented a test PR, so author identity, independent approval eligibility, and required CI behavior remain untested. The implementation PR's quality gate passed; that does not prove an agent-created PR triggers CI. | [Active ruleset](https://github.com/1024Adam/sports-analytics-ml/rules/28434964), [GitHub workflow event behavior](https://docs.github.com/actions/writing-workflows/choosing-when-your-workflow-runs/triggering-a-workflow), [Hydrogen workflow run](https://github.com/1024Adam/sports-analytics-ml/actions/runs/46564537644). |
| Command-policy blocker | The generated Gemini CLI command patterns did not allow `safeoutputs --help` or `git branch -a`. The model stopped without attempting an authenticated GitHub write or a workaround. Resolve the engine-compatible allowlist before another live PR test. | [Observed run](https://github.com/1024Adam/sports-analytics-ml/actions/runs/46564537644), [Gemini CLI command restrictions](https://geminicli.com/docs/tools/shell/#command-restrictions). |

## Bounded proof design and remaining verification

- The workflow triggers only on a push to `issue-51-verify-gemini-free-tier` that changes
  `.github/workflows/gemini-free-tier-proof.md`.
- The current workflow uses `gemini-4-hydrogen`, no GitHub tools, and the imported public
  `create-issue` skill, repository PR template, and synthetic task text as intended prompt
  context. The prompt directs the model not to inspect other repository files; the
  checked-out workspace is nevertheless available, so that instruction is not an
  enforced isolation boundary.
- The Hydrogen workflow allows up to 10 agent turns for file creation, committing, and
  the safe-output request, with a 10-minute agent execution timeout. Neither limit is a
  hard cap on provider request count.
- Issue creation, failure/report issues, threat detection, and merge are disabled. The
  only safe output is at most one non-draft PR to `main`, from the fixed
  `gemini-free-tier-proof` branch, changing only
  `docs/gemini-free-tier-proof.txt` with a one-line synthetic payload.
- Workflow permissions are empty by default; only the generated safe-output and
  conclusion jobs have contents and pull-request write access. The workflow does not use
  a ruleset bypass.
- Both authorized GH AW runs are complete. Flash failed on provider availability;
  Hydrogen inference and skill comprehension succeeded but command-policy denials
  prevented PR creation. No issue or test PR was created, and the proof workflow is
  manually disabled. Do not repeat the API request without renewed maintainer
  authorization. A retry or alternate model/project would be a separate provider call.

## Limits, failure handling, and disablement

- Free quotas are project-specific, can require account verification, and can change.
  Treat quota errors and unavailable services as a failed proof; do not switch projects,
  models, or billing tiers automatically.
- The Flash run logged nine 503 retries before failing, while the maintainer reported
  22 requests in AI Studio. `max-turns` does not cap API retries, and the numbered log
  messages are not a complete provider request count. That run's GH AW summary recorded
  zero tokens, but provider-side billing/accounting was not independently verified.
- The Hydrogen run demonstrated visible failure on denied tool permissions and emitted
  no PR. Quota exhaustion, missing API credentials, and missing GitHub write permissions
  have not been independently exercised. These must not be described as tested merely
  because the unavailable-service and command-policy failures stopped visibly.
- The proof disables AI threat analysis and is constrained to one synthetic text file.
  Do not reuse it for general code changes or treat it as a production-safe workflow.
- The checked-out workspace contains the repository's `AGENTS.md`. The prompt directs
  the model not to inspect other repository files, but repository access is not
  technically isolated to the imported skill.
- Do not send sensitive, confidential, or personal information to the Free-tier API.
- To disable the test, disable its GitHub Actions workflow, revoke the API key in AI
  Studio, and remove the `GEMINI_API_KEY` repository secret. Do not remove or alter the
  existing `COPILOT_GITHUB_TOKEN` as part of this issue.
- The proof workflow is currently manually disabled in GitHub Actions. Re-enable it only
  if a maintainer separately authorizes another run.

## Comparison with issue #46

Issue #46 evaluates Copilot Free and remains separate and unchanged. Its current findings
report failed Copilot authentication/upstream attempts and unverified PR identity,
approval, and CI behavior. Gemini offers distinct documented Free-tier API models, but
has a different data-use tradeoff, account-specific quotas, a deprecated Agentic
Workflows engine, and a Copilot threat-detection fallback that this bounded proof
disables. Hydrogen inference and imported skill comprehension succeeded in GH AW, but
command-policy denials blocked PR creation and its approval/CI checks. These results do
not validate issue #46's proposed controls.
