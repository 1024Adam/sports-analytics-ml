---
on:
  push:
    branches:
      - issue-51-verify-gemini-free-tier
    paths:
      - .github/workflows/gemini-free-tier-proof.md

permissions:
  contents: read

engine: gemini
model: gemini-4-hydrogen
max-turns: 10
timeout-minutes: 10

tools:
  github: false
  bash:
    - printf
    - safeoutputs
    - git status
    - git branch
    - git checkout
    - git add
    - git commit

safe-outputs:
  create-issue: false
  report-incomplete: false
  report-missing-data: false
  report-missing-tool: false
  noop: false
  report-failed-jobs: false
  report-failure-as-issue: false
  create-pull-request:
    max: 1
    draft: false
    fallback-as-issue: false
    base-branch: main
    preserve-branch-name: true
    github-token-for-extra-empty-commit: none
    allowed-branches:
      - gemini-free-tier-proof
    allowed-files:
      - docs/gemini-free-tier-proof.txt
    max-patch-files: 1
    max-patch-size: 1
  threat-detection: false
---

{{#runtime-import .github/skills/create-issue/SKILL.md}}

# Synthetic Gemini free-tier proof

Use the imported `create-issue` skill as prompt context only. Do not create an issue,
comment, label, or other GitHub resource except the single test pull request requested
below. Do not inspect repository files beyond the imported context, make external
requests, or use any provider other than the configured Gemini model. Use synthetic text
only.

Confirm in your response that the imported skill's name is `create-issue` and that it
requires showing a draft and getting confirmation before creating an issue. Then request
exactly one safe pull request with:

- Title: `Gemini free-tier proof (synthetic)`
- Branch: `gemini-free-tier-proof`
- Base: `main`
- Body: state that this is a synthetic free-tier engine and skill-context proof, no issue
  was created, and the public `create-issue` skill was explicitly imported as prompt
  context. Use the repository PR template below, preserving its headings, comments,
  checklist items, and ordering. Replace `Closes #` with `Refs #51` since this test does
  not resolve the issue. State that tests were not run by this agent; CI must verify the
  PR. Do not claim checks passed. Mark leakage and additional documentation N/A because
  this only adds synthetic text and changes no features or interfaces.
- A new file `docs/gemini-free-tier-proof.txt` containing only this exact line:
  `Gemini free-tier proof: synthetic request with imported create-issue skill; no issue created.`

Do not modify any other file. Do not merge the pull request.

## Repository PR template

{{#runtime-import .github/pull_request_template.md}}
