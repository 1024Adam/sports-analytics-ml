# Gemini Free-Tier Agentic Workflows Feasibility

**Issue:** [#51](https://github.com/1024Adam/sports-analytics-ml/issues/51)
**Status as of October 11, 2026:** a bounded proof is authorized and configured; its API
request, test PR, and CI behavior are not yet verified.

## Result

Google documents `gemini-3.8-flash` as a stable Gemini API model with free-of-charge
standard input and output tokens on the Free tier. This establishes that a free-eligible
model exists, not that every account, region, or project has the same quota. The maintainer
confirmed that the selected Google project is on the Free tier with billing disabled,
added `GEMINI_API_KEY` as a repository Actions secret, and explicitly authorized one
synthetic API request and a separate, non-destructive test-PR workflow. Only the secret's
name and timestamp were verified; its value was not accessed.

The one-run proof workflow is compiled and passes actionlint. It uses the exact model ID,
imports the public `create-issue` skill as prompt context, disables GitHub tools and AI
threat detection, and limits safe output to a single synthetic text-file PR. The workflow
does not create issues or merge. GH AW restores the repository's `AGENTS.md` into the
runtime; the prompt instructs the model not to inspect repository files beyond the
imported skill, but this is not a hard filesystem isolation boundary. Its source is
restricted to a push on the issue branch that changes the workflow file. No request or PR
has run yet, so account eligibility, actual spend, model/skill response, distinct author
identity, approval eligibility, and CI behavior remain unverified. This deliberately
narrow proof is not a production-ready workflow or a general security guarantee.

## Findings

| Area | Finding | Verification |
| --- | --- | --- |
| Model and quota | `gemini-3.8-flash` is stable and has free standard text-token pricing. Free-tier access is project/account-dependent; some projects require verification. The maintainer reports the selected project is Free tier with billing disabled; its live quota and regional availability have not been independently checked. | [Model and pricing](https://aistudio.google.com/docs/models/gemini-3.8-flash), [billing](https://aistudio.google.com/docs/billing), [rate limits](https://aistudio.google.com/docs/rate-limits). |
| Agentic Workflows engine | The Gemini CLI engine accepts `GEMINI_API_KEY` and exact model IDs. The engine is deprecated but remains supported; there is no published removal date. The compiled proof pins its actions and container images. | [Gemini engine reference](https://github.github.com/gh-aw/reference/engines/gemini/). |
| Repository skills | Repository skills live under `.github/skills/`, not Gemini CLI's workspace skill directories (`.gemini/skills/` or `.agents/skills/`). The proof explicitly imports `.github/skills/create-issue/SKILL.md` as prompt context. This is not native Gemini skill discovery and does not prove that the model follows the skill. | [Gemini CLI skills](https://github.com/google-gemini/gemini-cli/blob/main/docs/cli/skills.md), [Agentic Workflows imports](https://github.github.com/gh-aw/reference/imports/). |
| Gemini API spend and data | The maintainer reports a Free-tier project with Cloud Billing disabled, and the proof specifies a free-eligible model with no paid fallback. No API request has confirmed account eligibility or actual spend. Free-tier Gemini prompts and responses may be used by Google to improve its products, and human reviewers may process them. The workflow explicitly imports the public `create-issue` skill and asks the model not to inspect other repository files; GH AW also restores the public repository's `AGENTS.md` into the runtime, so this is not a hard data-isolation guarantee. | [Billing and project tiers](https://aistudio.google.com/docs/billing), [Gemini API terms](https://aistudio.google.com/docs/terms). |
| Runtime dependencies and permissions | The GH AW v1.2.2 compiler generated the workflow lock. Actions are pinned to commit SHAs and container images to digests. Workflow permissions are read-only by default; only the safe-output jobs that create the bounded PR receive `contents:write` and `pull-requests:write`. Issue/reporting outputs are disabled, and the compiled workflow has no `issues:write` permission. | Compiled `.github/workflows/gemini-free-tier-proof.lock.yml`; validated with `gh aw compile --strict --approve --actionlint --models --validate`. |
| GitHub Actions spend | Standard GitHub-hosted runner usage is free for public repositories. The workflow uses standard runners and does not configure paid external services or artifact retention. | [GitHub Actions billing](https://docs.github.com/en/billing/concepts/product-billing/github-actions). |
| Threat detection | GH AW's Gemini engine may otherwise fall back to Copilot for threat detection. The proof disables AI threat detection to avoid that separate provider call. This removes AI analysis and is acceptable only for the tightly constrained synthetic test; it is not evidence that a production workflow can safely disable detection. | [Gemini engine reference](https://github.github.com/gh-aw/reference/engines/gemini/), [threat detection](https://github.github.com/gh-aw/reference/threat-detection/). |
| Repository protection and CI | The active `main` ruleset requires one approval and the `Lint, Type Check & Offline Tests` status check. Existing issue #46 evidence shows failed Copilot workflow runs and no successful inference. This proof must still establish its generated PR identity, whether an independent maintainer can approve it, and whether required CI runs; `GITHUB_TOKEN`-created PR workflows may require manual approval. | [Active ruleset](https://github.com/1024Adam/sports-analytics-ml/rules/28434964), [GitHub workflow event behavior](https://docs.github.com/actions/writing-workflows/choosing-when-your-workflow-runs/triggering-a-workflow), [issue #46 findings](https://github.com/1024Adam/sports-analytics-ml/issues/46). |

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
- The default token permissions are read-only; only generated safe-output jobs have
  contents and pull-request write access. The workflow does not use a ruleset bypass.
- The proof is still pending. After the branch push, inspect the run without exposing
  secrets; verify the model response and skill context, PR author, approval eligibility,
  required CI result, and provider-side billing/quota status. Do not retry by changing
  project, model, or billing tier. If the run creates a PR, do not merge it; follow the
  explicitly authorized test scope and remove the test PR/branch after collecting the
  evidence.

## Limits, failure handling, and disablement

- Free quotas are project-specific, can require account verification, and can change.
  Treat quota errors and unavailable services as a failed proof; do not switch projects,
  models, or billing tiers automatically.
- Gemini CLI retry behavior and the provider's request accounting have not been
  independently tested. A successful GH AW run may make more than one model request;
  `max-turns: 3` is not a proven cap on provider-side retries or spend.
- The proof disables AI threat analysis and is constrained to one synthetic text file.
  Do not reuse it for general code changes or treat it as a production-safe workflow.
- GH AW restores the repository's `AGENTS.md` into the runtime. The prompt directs the
  model not to inspect other repository files, but repository access is not technically
  isolated to the imported skill.
- Do not send sensitive, confidential, or personal information to the Free-tier API.
- To disable the test, disable its GitHub Actions workflow, revoke the API key in AI
  Studio, and remove the `GEMINI_API_KEY` repository secret. Do not remove or alter the
  existing `COPILOT_GITHUB_TOKEN` as part of this issue.

## Comparison with issue #46

Issue #46 evaluates Copilot Free and remains separate and unchanged. Its current findings
report failed Copilot authentication/upstream attempts and unverified PR identity,
approval, and CI behavior. Gemini offers a distinct documented Free-tier API model, but
has a different data-use tradeoff, account-specific quotas, a deprecated Agentic
Workflows engine, and a Copilot threat-detection fallback that this bounded proof
disables. The proof is not yet run and does not validate issue #46's proposed controls.
