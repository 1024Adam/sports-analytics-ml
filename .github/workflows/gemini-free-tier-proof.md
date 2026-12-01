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
model: gemini-3.8-flash
max-turns: 3

tools:
  github: false
  bash:
    - printf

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
comment, label, or other GitHub resource. Do not inspect repository files beyond the
imported skill, make external requests, or use any provider other than the configured
Gemini model. Use synthetic text only.

Confirm in your response that the imported skill's name is `create-issue` and that it
requires showing a draft and getting confirmation before creating an issue. Then request
exactly one safe pull request with:

- Title: `Gemini free-tier proof (synthetic)`
- Branch: `gemini-free-tier-proof`
- Base: `main`
- Body: state that this is a synthetic free-tier engine and skill-context proof, no issue
  was created, and the public `create-issue` skill was explicitly imported as prompt
  context.
- A new file `docs/gemini-free-tier-proof.txt` containing only this exact line:
  `Gemini free-tier proof: synthetic request with imported create-issue skill; no issue created.`

Do not modify any other file. Do not merge the pull request.
