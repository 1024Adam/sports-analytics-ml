---
on:
  push:
    branches: [issue-46-proof-once]
    paths: [.github/workflows/issue-46-proof.lock.yml]
permissions:
  contents: read
engine:
  id: copilot
  model: auto
timeout-minutes: 5
tools:
  edit: false
  github: false
  cli-proxy: false
  bash: ["cat"]
safe-outputs:
  create-issue: false
  report-failed-jobs: false
  report-failure-as-issue: false
  report-incomplete: false
  report-missing-tool:
    create-issue: false
  threat-detection:
    report-as-issue: false
---

# Free-tier feasibility test

Use the repository's `update-documentation` skill. Read
`.github/skills/update-documentation/SKILL.md`, and report the skill name and
one instruction from it. Do not edit files or create issues, comments, or pull
requests.
