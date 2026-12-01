# Gemini Free-Tier Agentic Workflows Feasibility

**Issue:** [#51](https://github.com/1024Adam/sports-analytics-ml/issues/51)
**Status as of December 1, 2026:** a direct synthetic request to `gemini-4-hydrogen`
succeeded. The separate Agentic Workflows proof using `gemini-3.8-flash` failed after
repeated `503 UNAVAILABLE` responses and produced no test PR.

## Result

Google documents `gemini-3.8-flash` as a stable Gemini API model with free-of-charge
standard input and output tokens on the Free tier. This establishes that a free-eligible
model exists, not that every account, region, or project has the same quota. The maintainer
confirmed that the selected Google project is on the Free tier with billing disabled,
added `GEMINI_API_KEY` as a repository Actions secret, and explicitly authorized one
synthetic API request and a separate, non-destructive test-PR workflow. Only the secret's
name and timestamp were verified; its value was not accessed.

A subsequent authorized [direct API test](https://github.com/1024Adam/sports-analytics-ml/actions/runs/46563790399)
used `gemini-4-hydrogen`, which Google documents as stable and free for standard input
and output on the Free tier. One `generateContent` request containing only synthetic text
returned HTTP 200 and the expected text, `Hydrogen synthetic proof OK`. The API reported
42 prompt tokens, 5 response tokens, 51 thinking tokens, and 98 total tokens. The test
used no repository checkout, tools, or automatic retries; its temporary workflow was
disabled and removed after the run. This demonstrates direct API access to Hydrogen,
not compatibility with GH AW, skill behavior, PR creation, or CI.

The proof workflow compiled and passed actionlint, then ran as
[Actions run 46560669270](https://github.com/1024Adam/sports-analytics-ml/actions/runs/46560669270).
GH AW validated that the `GEMINI_API_KEY` secret was present, and Gemini CLI initialized
with `gemini-3.8-flash`. The API returned repeated `503 UNAVAILABLE` responses stating the
model was experiencing high demand. The CLI logged nine retries before ending with
`TypeError: fetch failed`; GH AW recorded zero input/output tokens. The safe-output and
conclusion jobs failed because there was no model output. No issue or test PR was
created; only the run's standard logs and artifacts were uploaded. The workflow was
manually disabled after this run to prevent
another provider request. Account eligibility, actual billing, model/skill response,
distinct author identity, approval eligibility, and CI behavior remain unverified.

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
| Repository skills | Repository skills live under `.github/skills/`, not Gemini CLI's workspace skill directories (`.gemini/skills/` or `.agents/skills/`). The proof explicitly imports `.github/skills/create-issue/SKILL.md` as prompt context. This is not native Gemini skill discovery and does not prove that the model follows the skill. | [Gemini CLI skills](https://github.com/google-gemini/gemini-cli/blob/main/docs/cli/skills.md), [Agentic Workflows imports](https://github.github.com/gh-aw/reference/imports/). |
| Gemini API spend and data | The maintainer reports a Free-tier project with Cloud Billing disabled. The direct Hydrogen test used a free-eligible model and reported 98 total tokens; provider-side billing was not independently checked. The separate Flash GH AW run failed with repeated 503 errors and reported zero tokens. Free-tier Gemini prompts and responses may be used by Google to improve its products, and human reviewers may process them. The GH AW workflow imports the public `create-issue` skill and asks the model not to inspect other repository files, but repository access is not technically isolated to that skill. | [Billing and project tiers](https://aistudio.google.com/docs/billing), [Gemini API terms](https://aistudio.google.com/docs/terms). |
| Runtime dependencies and permissions | The GH AW v1.2.2 compiler generated the workflow lock. Actions are pinned to commit SHAs and container images to digests. Workflow permissions are empty by default; only the safe-output and conclusion jobs receive `contents:write` and `pull-requests:write`. Issue/reporting outputs are disabled, and the compiled workflow has no `issues:write` permission. | Compiled `.github/workflows/gemini-free-tier-proof.lock.yml`; validated with `gh aw compile --strict --approve --actionlint --models --validate`. |
| GitHub Actions spend | Standard GitHub-hosted runner usage is free for public repositories. The workflow uses standard runners and does not configure paid external services or artifact retention. | [GitHub Actions billing](https://docs.github.com/en/billing/concepts/product-billing/github-actions). |
| Threat detection | GH AW's Gemini engine may otherwise fall back to Copilot for threat detection. The proof disables AI threat detection to avoid that separate provider call. This removes AI analysis and is acceptable only for the tightly constrained synthetic test; it is not evidence that a production workflow can safely disable detection. | [Gemini engine reference](https://github.github.com/gh-aw/reference/engines/gemini/), [threat detection](https://github.github.com/gh-aw/reference/threat-detection/). |
| Repository protection and CI | The active `main` ruleset requires one approval and the `Lint, Type Check & Offline Tests` status check. Existing issue #46 evidence shows failed Copilot workflow runs and no successful inference. This proof failed before producing a PR, so author identity, independent approval eligibility, and required CI behavior remain untested; `GITHUB_TOKEN`-created PR workflows may require manual approval. | [Active ruleset](https://github.com/1024Adam/sports-analytics-ml/rules/28434964), [GitHub workflow event behavior](https://docs.github.com/actions/writing-workflows/choosing-when-your-workflow-runs/triggering-a-workflow), [issue #46 findings](https://github.com/1024Adam/sports-analytics-ml/issues/46). |

## Bounded proof design and remaining verification

- The workflow triggers only on a push to `issue-51-verify-gemini-free-tier` that changes
  `.github/workflows/gemini-free-tier-proof.md`.
- The request uses `gemini-3.8-flash`, no GitHub tools, and only the imported public
  `create-issue` skill plus synthetic task text as intended prompt context. The prompt
  directs the model not to inspect other repository files; GH AW nevertheless restores
  `AGENTS.md` into the runtime, so that instruction is not an enforced isolation boundary.
- Issue creation, failure/report issues, threat detection, and merge are disabled. The
  only safe output is at most one non-draft PR to `main`, from the fixed
  `gemini-free-tier-proof` branch, changing only
  `docs/gemini-free-tier-proof.txt` with a one-line synthetic payload.
- Workflow permissions are empty by default; only the generated safe-output and
  conclusion jobs have contents and pull-request write access. The workflow does not use
  a ruleset bypass.
- The authorized run completed unsuccessfully. Its GH AW usage summary reported zero
  tokens; nine logged 503 retries occurred before the CLI ended with a fetch error. No
  issue or test PR was created, and the proof workflow is now manually disabled. Do not
  repeat the API request without renewed maintainer authorization. A retry or alternate
  model/project would be a separate provider call.

## Limits, failure handling, and disablement

- Free quotas are project-specific, can require account verification, and can change.
  Treat quota errors and unavailable services as a failed proof; do not switch projects,
  models, or billing tiers automatically.
- The observed Gemini CLI retried the 503 response nine times before failing. This
  demonstrates that `max-turns: 3` does not cap API retries. The GH AW summary recorded
  zero tokens, but provider-side billing/accounting was not independently verified.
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
disables. Hydrogen succeeded in a direct API test, but its Agentic Workflows behavior
remains unverified; these results do not validate issue #46's proposed controls.
