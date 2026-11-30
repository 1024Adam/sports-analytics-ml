#!/usr/bin/env bash
set -euo pipefail

repo="${1:-1024Adam/sports-analytics-ml}"

failures=0
pass() { printf '[PASS] %s\n' "$1"; }
fail() { printf '[FAIL] %s\n' "$1"; failures=$((failures + 1)); }
warn() { printf '[WARN] %s\n' "$1"; }

if gh_aw_version=$(gh aw --version 2>/dev/null); then
  pass "gh-aw is installed ($gh_aw_version)"
else
  fail "gh-aw is not installed"
fi

if gh api "repos/$repo/actions/permissions" --jq '.enabled' | grep -qx true; then
  pass "GitHub Actions is enabled"
else
  fail "GitHub Actions is not enabled"
fi

if [[ -f .github/workflows/ci.yml ]]; then
  pass "Pull request CI workflow exists"
else
  fail "Pull request CI workflow is missing"
fi

if gh api "repos/$repo/branches/main/protection" >/dev/null 2>&1; then
  pass "main branch protection is configured"
else
  fail "main branch protection is not configured"
fi

if gh api "repos/$repo" --jq '.visibility' | grep -qx public; then
  pass "Repository is public"
else
  fail "Repository is not public"
fi

if gh secret list --repo "$repo" --json name 2>/dev/null |
  grep -q '"COPILOT_GITHUB_TOKEN"' ||
  gh secret list --repo "$repo" 2>/dev/null | grep -q '^COPILOT_GITHUB_TOKEN'; then
  warn "COPILOT_GITHUB_TOKEN is configured; confirm it is maintainer-owned and not over-provisioned"
else
  warn "COPILOT_GITHUB_TOKEN is not configured"
fi

warn "No Copilot request or paid-usage test was made"
warn "This repository has no organization billing or verified zero-spend control"

if (( failures > 0)); then
  printf '[BLOCKED] Fix the failed prerequisites before adding the software factory.\n'
  exit 1
fi

printf '[HOLD] Manual proof is still required; use a maintainer-approved plan and record the result.\n'
