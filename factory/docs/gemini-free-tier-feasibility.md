# Gemini Free-Tier Agentic Workflows Feasibility

> **Note:** This is a historical evaluation. The `gemini-suggestion-proof.yml` workflow
> and its offline tests described below were later removed; references to it as
> "retained" or "disabled" describe the state when this report was written.

**Issue:** [#51](https://github.com/1024Adam/sports-analytics-ml/issues/51)
**Status as of December 1, 2026:** Hydrogen inference and imported skill comprehension
succeeded in GH AW, whose PR proof remains blocked. A separately authorized, one-off
Flash-Lite synthetic proposal succeeded through the App-backed apply job and created
[test PR #54](https://github.com/1024Adam/sports-analytics-ml/pull/54). Automatic required
CI passed on its `pull_request` event, and the maintainer approved the same commit before
closing it without merging. Only the disabled proposal-pool proof is retained; the
blocked GH AW workflow and the temporary Flash-Lite workflow were removed.
The maintainer subsequently approved Flash-Lite as the third proposal fallback
and as eligible for all future worker roles; broader role routing is not implemented.

## Evaluation outcome and outstanding verification

This evaluation establishes free-eligible Gemini inference and imported skill
comprehension, and separately completes the constrained synthetic chain: model response,
validated application, App-authored PR, automatic required CI and independent human
approval. PR #54 has an `APPROVED` review from the maintainer on the same commit that
passed CI and remains unmerged. **This does not establish an end-to-end GH AW or
production software factory.** Remaining limitations are:

- **GH AW PR proof:** The last GH AW run failed to commit and exhausted quota; its
  identity fix has only been checked offline. The separate App-backed PR success does
  not verify GH AW's generated PR flow.
- **Failure handling:** Quota exhaustion, provider unavailability and restricted GitHub
  permissions were observed to fail visibly in the scenarios described below. The GH AW
  missing-key validator was inspected but not executed with an empty key; the
  repository-setting-specific issue-fallback path was also not tested live. A denied
  GH AW PR request can leave a synthetic branch requiring manual cleanup.
- **Request budget:** The earlier two-model pool's two-503 failure path is verified
  live; the expanded three-model pool is offline-tested only. Its three-request per-run
  limit does not track remaining per-model daily quotas across workflows. GH AW's
  internal provider retries remain uncontrolled.
- **Provider availability:** The latest authorized normal-pool run tested Hydrogen
  and Flash only; both returned 503. Successful fallback through the expanded
  Hydrogen-to-Flash-to-Flash-Lite pool remains unverified live. The one-off Flash-Lite
  exception verified App authentication,
  proposal-to-PR application, bot identity and automatic CI triggering, not successful
  availability of either normal proposal model.

### Spending-control evidence received

Maintainer-supplied screenshots reviewed on December 1, 2026 address the previously
missing configuration evidence:

- Gemini AI Studio labels the selected project **Free tier** and displays **Set up
  billing**, consistent with the maintainer's confirmation that billing is disabled.
  No paid fallback is configured in the proof.
- The repository owner's account-wide GitHub Actions budget is **$0**, with **Usage
  blocked** displayed. A separate usage screenshot shows no billable Actions usage.
  The repository is public and the proofs use standard GitHub-hosted runners.
- The Gemini rate-limit screen shows the following limits for the selected project:

  | Model | Requests/minute | Tokens/minute | Requests/day |
  | --- | ---: | ---: | ---: |
  | Gemini 4 Hydrogen | 5 | 250,000 | 20 |
  | Gemini 3.8 Flash | 5 | 250,000 | 20 |
  | Gemini 3.5 Flash Lite | 15 | 250,000 | 500 |

These are screenshot-verified settings, not an independently executed billing audit or
a test of enforcement at the budget boundary. They resolve the spending-configuration
evidence blocker for the current constrained proof; do not infer a future guarantee
if the account settings, repository, runners or dependencies change. The screenshots
were reviewed in-session and are not committed. The 20-request daily limit is per model
as displayed, not a single shared pool cap. Current remaining quota and reset time
still need checking before an authorized run.

The retained proposal-pool proof remains disabled. The GH AW workflow was removed
because its PR flow remained blocked and its internal provider retries were uncontrolled.
A maintainer can review this as an evaluation with limitations; further verification
is optional and requires separate authorization, available quota and unchanged spend
controls. Resuming GH AW would require a separately scoped restoration and bounded
provider requests, not simply re-enabling a workflow.
Review and merge the implementation PR before closing the issue; do not imply that
closing it demonstrates the unverified GH AW or production behavior.

### Archived GH AW evidence

The removed GH AW [source](https://github.com/1024Adam/sports-analytics-ml/blob/c8e68e4da4c80658ca9d2ac925079eca5279ebc4/.github/workflows/gemini-free-tier-proof.md)
and [compiled workflow](https://github.com/1024Adam/sports-analytics-ml/blob/c8e68e4da4c80658ca9d2ac925079eca5279ebc4/.github/workflows/gemini-free-tier-proof.lock.yml)
remain available at a fixed commit, alongside the linked Actions runs and findings
below. GH AW configuration, compilation and execution details in this report describe
that archived experiment, not a workflow retained in the current tree. Its now-unused
action lock and generated-file marker were also removed; the downloaded-log ignore
rule remains to keep local historical logs out of version control.

## Synthetic worker-pool proof

The disabled proposal-only proof implements an offline-tested synthetic-only pool.
An earlier two-model version also has a live two-503 failure-path check:

1. `gemini-4-hydrogen` is the primary proposal worker.
2. `gemini-3.8-flash` is tried only after a retryable HTTP 503 from Hydrogen.
3. `gemini-3.5-flash-lite` is the last proposal fallback, attempted once only after
   eligible HTTP 503s from both preceding models. If all three return 503, the run fails.

Following the successful one-off synthetic exception below, the maintainer removed
Flash-Lite's reviewer-only policy restriction. It is now eligible for proposal, review,
implementation and remediation in the future worker design. The current POC implements
only synthetic proposal selection and a separate deterministic apply job, not reviewer,
implementation or remediation orchestration. Broader role eligibility does not relax
data restrictions, output validation, CI or independent human approval. Model review
quality and non-synthetic implementation/remediation quality remain untested.

The pool attempts each proposal model at most once per run, with a 12-15 second
jittered delay before Flash and a 24-30 second delay before Flash-Lite. This run-local
suppression prevents retrying a failed model during that run; it does not persist
breaker state across runs or implement timed recovery. The proof makes at most three
API attempts, matching the agreed three-attempt total budget. It stops visibly on quota,
authentication, transport, other HTTP, or invalid-response failures, without switching to evade quota exhaustion
or using a paid fallback. No reviewer request is included in this proof.

All three workers receive the same synthetic prompt, have no model or GitHub write tools,
and must pass the same output validation; application is a separate controlled job.
A future model review would not substitute for independent human approval. The existing
synthetic allowlist is not a general-purpose patch safety mechanism.

The pool's daily usage must be budgeted manually per model across workflows and manual
calls; remaining quotas, unchanged billing controls and availability must be checked
before use.
The models share a provider, so their outages may be correlated. Offline tests verify
the selection order and failure paths. A live run verified model switching and stopping
after two 503s, but successful fallback remains untested live. Flash-Lite's successful
synthetic responses do not establish high availability or code-review suitability.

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

At the maintainer's request, a later [single-request direct API test](https://github.com/1024Adam/sports-analytics-ml/actions/runs/46672638288)
used `gemini-3.5-flash-lite`. Google lists it as stable and free for standard input
and output on the Free tier; its [deprecation schedule](https://aistudio.google.com/docs/deprecations)
currently lists no announced shutdown date. The synthetic request returned HTTP 200
and the allowlisted line `Synthetic factory proof: proposals are reviewed.` The API
reported 40 prompt tokens, 8 output tokens, and 48 total tokens. The test made one
request without retries, checkout, model tools, or GitHub write permissions; its
temporary workflow was disabled and removed. This validates inference and the response
shape only, not GH AW, skill availability, application, PR creation, or CI.
Google's [model documentation](https://aistudio.google.com/docs/models/gemini-3.5-flash-lite)
does not establish this project's actual requests-per-day limit; quota is account- and
project-dependent, and provider billing was not independently verified.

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

With additional maintainer authorization, explicit Gemini-compatible command prefixes
were added for `safeoutputs`, `git status`, `git branch`, `git checkout`, `git add`, and
`git commit`. An offline check against the actual Gemini CLI 0.64.0 policy engine
reproduced both original denials, then verified eight required commands were allowed
and five unrelated or compound commands were denied. No shell tools or provider calls
were executed by that check. Direct `git push`, `gh pr create`, external `curl`, and
chaining an allowed command with `curl` remained denied. GitHub permissions and the
single-file output restriction were unchanged.

The corrected [Hydrogen run 46565618474](https://github.com/1024Adam/sports-analytics-ml/actions/runs/46565618474)
successfully invoked the safe-output CLI help and Git commands, wrote the exact synthetic
file, and created a local branch. Its commit failed with `Author identity unknown`;
the agent then received `You have exhausted your daily quota on this model` and exited
with code 173. Gemini CLI reported 113,389 total tokens and six tool calls. No test PR
was created, no model/billing fallback was attempted, and the workflow was disabled.
This demonstrates visible quota-exhaustion failure without a GitHub write.

The workflow now configures the public `github-actions[bot]` identity in the checkout's
local Git config before agent execution, without expanding the agent's Git permissions.
An offline isolated-repository check verified that Git resolves both author and committer
identities from this configuration with no author/committer environment variables.
Compilation and actionlint passed. The identity preparation has not been tested in a live
GH AW workflow; subsequent direct API experiments did not exercise it. A later authorized
GH AW run requires quota to be available. PR author identity, human approval eligibility,
and CI triggering for an agent-created PR remain untested.

The workflow imports the public `create-issue` skill as prompt context, disables GitHub
tools and AI threat detection, and limits safe output to one synthetic text-file PR. The
prompt tells the model not to inspect repository files beyond the imported skill, but the
checked-out repository is available in the runtime; this is not a hard filesystem
isolation boundary. This deliberately narrow proof is not a production-ready workflow or
a general security guarantee.

## Separate proposal-only experiment

The maintainer requested a second, more restrictive proof: Gemini proposes synthetic
content, while a separate deterministic process validates and applies it. The
`gemini-suggestion-proof.yml` workflow uses a direct Gemini API request, not GH AW.
Its initial runs used Hydrogen; after a Flash test it was switched back to Hydrogen.
Its proposal job has no GitHub token permissions, no repository checkout, no model tools,
and sends only a synthetic prompt. It accepts exactly one complete response matching
one of three fixed single-line suggestions.

The proof now makes at most three requests per run: Hydrogen first and, on eligible
HTTP 503s, Flash after a 12-15 second delay, then Flash-Lite after a 24-30 second delay
(12 and 24 seconds plus up to 25% jitter).
Other HTTP statuses, including 429 quota errors and authentication failures, transport
errors, and invalid HTTP 200 responses fail without another request. A 503 response
explicitly reporting `RESOURCE_EXHAUSTED`, `UNAUTHENTICATED`, or `PERMISSION_DENIED`
also stops immediately. There is no paid fallback. The five-minute proposal-job
timeout accommodates the request and delay budgets. The policy does not use
`Retry-After` or coordinate across workflow runs. Offline tests cover the failure and
success paths; the live pool runs below verified the two-503 failure path only.

The maintainer authorized an end-to-end attempt on December 1:
[worker-pool run](https://github.com/1024Adam/sports-analytics-ml/actions/runs/46683555656).
Hydrogen returned HTTP 503; the coordinator waited 14 seconds, then Flash returned
HTTP 503 `UNAVAILABLE` for high demand. Exactly two requests were logged; Flash-Lite
was not called. The proposal job failed visibly and the apply job was skipped.
No synthetic branch or PR was created. The workflow was disabled again after the
authorized run was registered, and the GH AW proof remained disabled throughout.
This validates bounded fallback on real provider failures, not an end-to-end PR.

The failed live attempt was configured with `GITHUB_TOKEN` for application; GitHub
normally suppresses subsequent workflow runs triggered by that token's PR events. The deterministic apply
job now mints a short-lived GitHub App installation token using the pinned
`actions/create-github-app-token` action. The token is restricted to this repository
and requests only Contents write and Pull requests write (plus implicit Metadata read).
The job's default `GITHUB_TOKEN` has no permissions, and there is no fallback to it.
The action revokes the installation token at job completion by default; installation
tokens also expire after one hour. No token, private key or App configuration is passed
to the proposal job or Gemini.

Configure a dedicated GitHub App installed only on this repository with Contents and
Pull requests read/write permissions, no administration permission and no ruleset bypass.
Under repository Settings > Secrets and variables > Actions, set repository variable
`FACTORY_APP_ID` to the App ID (not the Client ID) and repository secret
`FACTORY_APP_PRIVATE_KEY` to the complete PEM private key. No GitHub Environment is
required. The apply job reports missing configuration before attempting token creation;
invalid credentials or insufficient installation permissions must fail the action
without a default-token fallback.

The configured variable and secret names were verified present, without reading the
secret value. Offline tests verify missing-configuration failures, credential isolation,
repository and permission scoping, and the apply script's existing fail-closed paths.
The later one-off Flash-Lite test below verified App authentication, bot PR authorship,
automatic required-CI triggering and actual independent human approval. This token
change does not change GH AW's generated workflow. Do not bypass the required check or
present a manual CI run as evidence of automatic triggering.

After App-token integration, the maintainer authorized another
[end-to-end attempt](https://github.com/1024Adam/sports-analytics-ml/actions/runs/46701278526)
on December 1 at 17:17 UTC. Hydrogen returned HTTP 503; after a 13-second delay,
Flash also returned HTTP 503 `UNAVAILABLE` for high demand. Exactly two requests were
logged; no Flash-Lite request was made. Apply was skipped, so no App token was minted
and neither authentication nor PR creation nor automatic CI was exercised. Independent
lookups found no synthetic branch or PR. Both proof workflows were confirmed disabled
afterward. No additional provider attempts were made.

A separate job independently checks the allowlist and uses GitHub's API to create a
single fixed text file on a new branch based on `main`, then requests a non-draft test
PR. It refuses to overwrite an existing branch or file and grants the App token
only to this application job. If PR creation fails after branch creation, it attempts
to remove that branch only if its tip is still the exact commit the job created. The
workflow never merges or bypasses repository protection. Its strict allowlist is for
this synthetic proof, not a general-purpose patch validation mechanism.

This experiment does not demonstrate GH AW's suggestion-only support or arbitrary
patch safety. Automatic CI triggering and independent human approval were
verified by the one-off test below. As with the earlier experiments, the workflow
should be disabled after an authorized run and must not automatically retry quota or
other non-503 errors.

### One-off Flash-Lite synthetic proposal exception

Before broadening Flash-Lite's role policy, the maintainer explicitly approved one
isolated Flash-Lite proposal-to-PR attempt,
with at most one request and no merge or protection bypass:
[run 46702591044](https://github.com/1024Adam/sports-analytics-ml/actions/runs/46702591044).
The temporary workflow differed from the normal proof only in its name, trigger path,
single-model list and displayed attempt ceiling; its validator and App-backed apply job
were unchanged. Offline checks verified five actual one-off script cases (valid 200,
503, 429, invalid 200 and transport failure), a one-call ceiling with no sleep, and
byte-for-byte equality of the apply job. The 30 existing focused tests, actionlint and
diff checks also passed.

Flash-Lite returned HTTP 200 on its sole request and the validated line
`Synthetic factory proof: proposals are reviewed.` The separate apply job successfully
minted the repository-scoped App token, created
[PR #54](https://github.com/1024Adam/sports-analytics-ml/pull/54) as
`sports-analytics-factory`, and revoked the token at job completion. Independent
inspection verified exactly one added line in `docs/gemini-suggestion-proof.txt` and
commit `4b2616de496003e4ad1d2f66336d5a76b8fd2f03`, authored by the App bot.
[Required CI run 46702660883](https://github.com/1024Adam/sports-analytics-ml/actions/runs/46702660883)
started automatically on `pull_request` for that same commit, not by manual dispatch,
and passed. Ruff check, Ruff format check, Mypy and the offline coverage gate all
passed: 774 tests, 91.24% coverage on the test PR's main-based tree. This is separate
from the implementation branch's 804-test, 91.09% gate.
The existing main ruleset still requires one approval and the quality-gate check; no
protection was changed or bypassed. At 17:31:58 UTC on December 1, the maintainer
submitted an `APPROVED` review on that same commit. GitHub reports the PR's review
decision as `APPROVED`; the approving human account is distinct from the App author.

The temporary workflow was disabled after its run was registered and removed afterward.
Both normal proofs remained disabled throughout. PR #54 is retained approved and
unmerged as evidence. This demonstrates synthetic proposal-to-PR orchestration with
independent human approval, not GH AW skill handling in the same run, a production
software factory or a quality evaluation of Flash-Lite for broader roles. The later
decision to allow all future roles and add it as the third proposal fallback is documented above; it was not
part of this one-off run.

The [authorized run](https://github.com/1024Adam/sports-analytics-ml/actions/runs/46657419319/attempts/1)
and one [separately authorized retry](https://github.com/1024Adam/sports-analytics-ml/actions/runs/46657419319/attempts/2)
each made one request and received HTTP 503 `UNAVAILABLE` for high demand. Both proposal
jobs failed visibly, both application jobs were skipped, and no test branch or PR was
created. The workflow was manually disabled. No successful live model proposal or
end-to-end application was demonstrated; retrying requires a separate authorized run.
At the maintainer's request, a subsequent [Flash run](https://github.com/1024Adam/sports-analytics-ml/actions/runs/46660603423)
also made one request and received HTTP 503 `UNAVAILABLE` for high demand. Its apply
job was skipped, and no test PR was created. The workflow was disabled again.
After switching back at the maintainer's request, a further
[Hydrogen run](https://github.com/1024Adam/sports-analytics-ml/actions/runs/46661096979)
also made one request and received HTTP 503 `UNAVAILABLE` for high demand. Its apply
job was skipped, no test PR was created, and the workflow remains disabled.

An authorized [source-free model comparison](https://github.com/1024Adam/sports-analytics-ml/actions/runs/47198388619)
made one Hydrogen request using the issue #71 fixture and received HTTP 503.
The comparison stopped without calling Flash-Lite, executing a proposal, or creating a PR.
It did not establish the models' relative coding quality or current Flash-Lite availability.

Offline checks exercised eight response-validation cases, including incomplete,
multi-part, unexpected, and tool-call responses. Mocked GitHub API tests verified the
fixed-file application, rejection of unexpected input and existing targets, and branch
cleanup after a simulated PR-creation failure. These tests do not establish that the
repository permits the real workflow token to create PRs, or that its PR will trigger
CI. Offline workflow tests exercise the actual retry and proposal-step logic with mocked
requests and delays, including exhaustion, quota and transport failures, and invalid
responses. A missing API key stops before any request or output. Mocked GitHub 403
responses during blob creation, branch creation, and PR creation propagate as failures.
When PR creation is denied after branch creation, cleanup removes the branch if
permitted; a simulated cleanup denial emits a warning and leaves the branch for manual
removal. These offline tests exercise the proposal-only scripts, not GitHub's live
permission enforcement or GH AW's generated safe-output handler. Actionlint also
passed on the workflow.

A separate GH AW safe-output test used the same pinned handler, synthetic agent output
and patch, and restricted Actions tokens, without invoking Gemini. With contents and
PR read-only, [the handler failed visibly](https://github.com/1024Adam/sports-analytics-ml/actions/runs/46669579162)
when the signed push and Git push were denied; the latter returned HTTP 403. With
contents write but PR read-only, [a second run](https://github.com/1024Adam/sports-analytics-ml/actions/runs/46670251875)
pushed the synthetic branch, then failed visibly on HTTP 403 when creating the PR.
For that error, it reported fallback-as-issue was disabled and did not create an issue.
Unlike the proposal-only apply job, the GH AW handler left the branch behind. The
maintainer authorized this test and cleanup; the exact commit was verified and deleted
with a lease. Neither run created a PR. The test wrapper marked expected handler
failures as passing; the temporary workflow was disabled and removed.

Source inspection of the pinned GH AW handler also shows a separate special case for
the repository setting error `GitHub Actions is not permitted to create or approve
pull requests`: it attempts an issue fallback before the `fallback_as_issue` check.
That specific error path was not tested live. Keep issue write permission disabled and
do not treat the configuration alone as a guarantee against that fallback attempt.
The [pinned missing-key validator](https://github.com/github/gh-aw-actions/blob/53d0749e19424a918acd82b4d140264ce48f2f14/setup/sh/validate_multi_secret.sh)
was inspected separately: it reports an error, sets a failed verification output and
exits nonzero when the key is empty. The compiled workflow places it in activation
before the agent job. This is source inspection only, not a missing-key execution test.

A separately authorized [live GitHub Actions permission check](https://github.com/1024Adam/sports-analytics-ml/actions/runs/46668154948)
executed the proposal-only scripts through a temporary test wrapper, without a Gemini
request. With an explicitly empty key, the proposal script failed before any request
or output. With a read-only contents token, GitHub returned 403 on blob creation and
the apply script failed. With contents write but pull-request read permissions, GitHub
returned 403 on PR creation; the apply script deleted its synthetic branch and propagated
the denial. The wrapper recognized these expected errors, so the test jobs passed.
An independent branch lookup confirmed the branch was absent afterward. This does not
test GH AW's generated handler or real-secret removal; the temporary workflow was
disabled and removed.

## Findings

| Area | Finding | Verification |
| --- | --- | --- |
| Model and quota | The selected project's screenshot shows Free tier and per-model limits: Hydrogen and Flash each have 5 RPM, 250,000 TPM and 20 RPD; Flash-Lite has 15 RPM, 250,000 TPM and 500 RPD. Limits can change; remaining quota must be checked before use. | Maintainer screenshot reviewed December 1, 2026; [rate limits](https://aistudio.google.com/docs/rate-limits). |
| Agentic Workflows engine | The evaluated Gemini CLI engine accepted `GEMINI_API_KEY` and exact model IDs. At evaluation it was deprecated but supported, with no published removal date. The archived compiled proof pinned actions and container images; it is no longer retained as an executable workflow. | [Gemini engine reference](https://github.github.com/gh-aw/reference/engines/gemini/), [archived workflow](https://github.com/1024Adam/sports-analytics-ml/blob/c8e68e4da4c80658ca9d2ac925079eca5279ebc4/.github/workflows/gemini-free-tier-proof.lock.yml). |
| Repository skills | Repository skills live under `.github/skills/`, not Gemini CLI's workspace skill directories (`.gemini/skills/` or `.agents/skills/`). The proof imports `.github/skills/create-issue/SKILL.md` as prompt context. Hydrogen correctly identified the skill and its draft/confirmation rule in the workflow run. This demonstrates prompt-context availability and comprehension, not native discovery or general compliance with every skill procedure. | [Hydrogen workflow run](https://github.com/1024Adam/sports-analytics-ml/actions/runs/46564537644), [Gemini CLI skills](https://github.com/google-gemini/gemini-cli/blob/main/docs/cli/skills.md), [Agentic Workflows imports](https://github.github.com/gh-aw/reference/imports/). |
| Gemini API spend and data | The screenshot shows Free tier and Set up billing, supporting the maintainer's confirmation that billing is disabled; no paid fallback is configured. This is configuration evidence, not an independent billing audit. Free-tier Gemini prompts and responses may be used by Google to improve its products, and human reviewers may process them. The GH AW workflow imports public context and asks the model not to inspect other repository files, but repository access is not technically isolated to that context. | Maintainer screenshot reviewed December 1, 2026; [billing](https://aistudio.google.com/docs/billing), [Gemini API terms](https://aistudio.google.com/docs/terms). |
| Archived GH AW dependencies and permissions | The GH AW v1.2.2 compiler generated the removed workflow lock, with actions pinned to SHAs and container images to digests. Permissions were empty by default; only safe-output and conclusion jobs received `contents:write` and `pull-requests:write`. Issue/reporting outputs and `issues:write` were absent. This is historical evidence, not the retained proposal pool's permission design. | [Archived compiled workflow](https://github.com/1024Adam/sports-analytics-ml/blob/c8e68e4da4c80658ca9d2ac925079eca5279ebc4/.github/workflows/gemini-free-tier-proof.lock.yml); previously validated with `gh aw compile --strict --approve --actionlint --models --validate`. |
| GitHub Actions spend | The owner's account-wide Actions budget screenshot shows $0 and Usage blocked; a separate usage screenshot shows no billable Actions usage. The public repository uses standard runners and GH AW's generated log/artifact uploads. Budget-boundary enforcement was not exercised. | Maintainer screenshots reviewed December 1, 2026; [GitHub Actions billing](https://docs.github.com/en/billing/concepts/product-billing/github-actions). |
| Threat detection | GH AW's Gemini engine may otherwise fall back to Copilot for threat detection. The proof disables AI threat detection to avoid that separate provider call. This removes AI analysis and is acceptable only for the tightly constrained synthetic test; it is not evidence that a production workflow can safely disable detection. | [Gemini engine reference](https://github.github.com/gh-aw/reference/engines/gemini/), [threat detection](https://github.github.com/gh-aw/reference/threat-detection/). |
| Repository protection and CI | The active `main` ruleset requires one approval and the `Lint, Type Check & Offline Tests` check. The one-off App-backed Flash-Lite test created PR #54 with a bot author distinct from the maintainer, automatically triggered required CI on its `pull_request` event, and received the maintainer's APPROVED review on the same commit; CI passed. The PR remains unmerged. GH AW's own PR flow remains unverified. | [Active ruleset](https://github.com/1024Adam/sports-analytics-ml/rules/28434964), [test PR and approval](https://github.com/1024Adam/sports-analytics-ml/pull/54), [automatic CI](https://github.com/1024Adam/sports-analytics-ml/actions/runs/46702660883). |
| Command-policy fix | Generated `:*` patterns did not permit `safeoutputs --help` or `git branch -a`. Explicit command prefixes fixed these denials in an offline check against the pinned CLI and the subsequent live run. Direct pushes and unapproved commands remain denied. | [Initial denial](https://github.com/1024Adam/sports-analytics-ml/actions/runs/46564537644), [Corrected run](https://github.com/1024Adam/sports-analytics-ml/actions/runs/46565618474), [Gemini CLI command restrictions](https://geminicli.com/docs/tools/shell/#command-restrictions). |
| Archived GH AW limitations | The corrected run could not commit because Git lacked a usable author identity, then failed on the daily model quota. The subsequent local bot identity setup was checked offline only. The GH AW files were removed rather than treating those gaps as resolved. | [Corrected run](https://github.com/1024Adam/sports-analytics-ml/actions/runs/46565618474). |

## Archived GH AW proof design and remaining verification

This section describes the removed GH AW experiment; see the fixed source links above.
The retained proposal-pool workflow is described separately and does not use GH AW.

- The workflow triggers only on a push to `issue-51-verify-gemini-free-tier` that changes
  `.github/workflows/gemini-free-tier-proof.md`.
- The archived workflow used `gemini-4-hydrogen`, no GitHub tools, and the imported public
  `create-issue` skill, repository PR template, and synthetic task text as intended prompt
  context. The prompt directs the model not to inspect other repository files; the
  checked-out workspace is nevertheless available, so that instruction is not an
  enforced isolation boundary.
- The Hydrogen workflow allows up to 10 agent turns for file creation, committing, and
  the safe-output request, with a 10-minute agent execution timeout. Neither limit is a
  hard cap on provider request count.
- A pre-agent step sets the bot commit identity in the local checkout's Git config.
  The agent does not receive additional `git config` or push permissions.
- Issue creation, failure/report issues, threat detection, and merge are disabled by
  configuration; the special issue-fallback attempt described above is an exception to
  that configuration guard. Issue write permission is not granted. The only configured
  safe output is at most one non-draft PR to `main`, from the fixed
  `gemini-free-tier-proof` branch, changing only
  `docs/gemini-free-tier-proof.txt` with a one-line synthetic payload.
- Workflow permissions are empty by default; only the generated safe-output and
  conclusion jobs have contents and pull-request write access. The workflow does not use
  a ruleset bypass.
- All three authorized GH AW runs are complete. Flash failed on provider availability;
  Hydrogen inference and skill comprehension succeeded. The command-policy correction
  was demonstrated live, but the last run could not commit and then exhausted quota.
  No GH AW issue or test PR was created. Its Actions entry remains disabled, and the
  source and compiled workflow were removed. Resumption would require separate scope,
  bounded provider requests, maintainer authorization and available quota; do not switch
  model, project, credentials or billing tier to evade exhausted quota.

## Limits, failure handling, and disablement

- Free quotas are project-specific, can require account verification, and can change.
  Treat quota errors as a failed proof; do not switch projects, models, or billing tiers
  to evade them. Only the direct proposal-only proof switches models automatically, and
  only after an eligible HTTP 503.
- The screenshot shows separate 20-request daily limits for Hydrogen and Flash, and
  500 for Flash-Lite. Account for requests per model across workflows and manual calls.
  Reserve one request for each of Hydrogen, Flash and Flash-Lite for a proposal-only
  pool run. The three-request per-run limit does not track remaining daily quotas.
  Do not start a run if its full request budget is unavailable. Reset time and current
  remaining requests must be checked before use.
- The Flash run logged nine 503 retries before failing, while the maintainer reported
  22 requests in AI Studio. `max-turns` does not cap API retries, and the numbered log
  messages are not a complete provider request count. That run's GH AW summary recorded
  zero tokens, but provider-side billing/accounting was not independently verified.
  The new three-attempt pool applies only to the direct proposal-only workflow, not
  GH AW's internal Gemini CLI retries. The GH AW proof was removed; do not restore it
  unless request consumption can be bounded and a maintainer authorizes that work.
- Hydrogen GH AW runs demonstrated visible failure on denied tool permissions and on
  model quota exhaustion, without a PR. The separate proposal-only proof's missing-key
  guard and restricted GitHub token failures were checked live as well as offline.
  GH AW's safe-output handler also visibly failed on restricted contents and PR tokens,
  but its missing-key validator remains untested. GH AW left a branch after PR denial;
  inspect and remove an unchanged synthetic branch manually when appropriate. A failed
  proposal-only cleanup may also leave a branch behind.
- The archived GH AW proof disabled AI threat analysis; the retained direct-API proof
  gives the model no tools or checkout. Both were constrained to one synthetic text
  file. Do not reuse either as a general or production-safe patch workflow.
- The archived GH AW checkout contained the repository's `AGENTS.md`. Its prompt
  directed the model not to inspect other files, but that was not a technical isolation
  boundary. The retained proposal job does not check out the repository.
- Do not send sensitive, confidential, or personal information to the Free-tier API.
- To disable the test, disable its GitHub Actions workflow, revoke the API key in AI
  Studio, and remove the `GEMINI_API_KEY` repository secret. Do not remove or alter the
  existing `COPILOT_GITHUB_TOKEN` as part of this issue.
- The proposal-pool workflow was manually disabled and has since been removed from the tree.

## Comparison with issue #46

Issue #46 evaluates Copilot Free and remains separate and unchanged. Its current findings
report failed Copilot authentication/upstream attempts and unverified PR identity,
approval, and CI behavior. Gemini offers distinct documented Free-tier API models, but
has a different data-use tradeoff, account-specific quotas, a deprecated Agentic
Workflows engine, and a Copilot threat-detection fallback that this bounded proof
disables. Hydrogen inference and imported skill comprehension succeeded in GH AW.
The command-policy fix was verified live, but a missing commit identity and exhausted
quota blocked GH AW PR creation and its approval/CI checks. Separately, the authorized
Flash-Lite synthetic exception completed App-authored PR creation, automatic CI and
independent human approval. These results do not validate issue #46's proposed controls.
