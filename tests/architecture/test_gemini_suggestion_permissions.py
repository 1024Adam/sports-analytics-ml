"""Verify the proposal proof's GitHub permission failures without network access."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import textwrap
from pathlib import Path
from typing import Any

import pytest

WORKFLOW = (
    Path(__file__).resolve().parents[2] / ".github" / "workflows" / "gemini-suggestion-proof.yml"
)


@pytest.mark.skipif(shutil.which("node") is None, reason="github-script requires Node.js")
@pytest.mark.parametrize(
    ("failure", "expected_calls", "expected_warnings"),
    [
        ("createBlob", ["getBranch", "getRef", "getContent", "createBlob"], []),
        (
            "createRef",
            [
                "getBranch",
                "getRef",
                "getContent",
                "createBlob",
                "createTree",
                "createCommit",
                "createRef",
            ],
            [],
        ),
        (
            "pulls.create",
            [
                "getBranch",
                "getRef",
                "getContent",
                "createBlob",
                "createTree",
                "createCommit",
                "createRef",
                "pulls.create",
                "getRef",
                "deleteRef",
            ],
            [],
        ),
        (
            "cleanup",
            [
                "getBranch",
                "getRef",
                "getContent",
                "createBlob",
                "createTree",
                "createCommit",
                "createRef",
                "pulls.create",
                "getRef",
                "deleteRef",
            ],
            ["Could not clean up gemini-suggestion-proof: delete denied"],
        ),
    ],
)
def test_missing_github_permissions_stop_and_report_cleanup(
    failure: str, expected_calls: list[str], expected_warnings: list[str]
) -> None:
    workflow = WORKFLOW.read_text(encoding="utf-8")
    start = workflow.index("          script: |\n") + len("          script: |\n")
    script = textwrap.dedent(workflow[start:])
    harness = r"""
const calls = [];
const warnings = [];
const failure = process.env.FAILURE;
let branchCreated = false;
function denied(message) { return Object.assign(new Error(message), { status: 403 }); }
function missing() { return Object.assign(new Error('not found'), { status: 404 }); }
const github = { rest: {
  repos: {
    getBranch: async () => {
      calls.push('getBranch');
      return {data: {commit: {sha: 'base', commit: {tree: {sha: 'base-tree'}}}}};
    },
    getContent: async () => { calls.push('getContent'); throw missing(); },
  },
  git: {
    getRef: async () => {
      calls.push('getRef');
      if (!branchCreated) throw missing();
      return {data: {object: {sha: 'commit'}}};
    },
    createBlob: async () => {
      calls.push('createBlob');
      if (failure === 'createBlob') throw denied('contents denied');
      return {data: {sha: 'blob'}};
    },
    createTree: async () => { calls.push('createTree'); return {data: {sha: 'tree'}}; },
    createCommit: async () => { calls.push('createCommit'); return {data: {sha: 'commit'}}; },
    createRef: async () => {
      calls.push('createRef');
      if (failure === 'createRef') throw denied('contents denied');
      branchCreated = true;
    },
    deleteRef: async () => {
      calls.push('deleteRef');
      if (failure === 'cleanup') throw denied('delete denied');
      branchCreated = false;
    },
  },
  pulls: { create: async () => {
    calls.push('pulls.create'); throw denied('pull requests denied');
  }},
}};
const core = {
  warning: message => warnings.push(message),
  notice: () => { throw new Error('unexpected success'); },
};
const context = {repo: {owner: 'example', repo: 'example'}};
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
(async () => {
  try {
    await new AsyncFunction('github', 'context', 'core', process.env.SCRIPT)(github, context, core);
    console.log(JSON.stringify({ok: true, calls, warnings, branchCreated}));
  } catch (error) {
    console.log(JSON.stringify({ok: false, error: error.message, calls, warnings, branchCreated}));
  }
})();
"""
    result = subprocess.run(
        ["node", "-e", harness],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
        env={
            **os.environ,
            "SCRIPT": script,
            "FAILURE": failure,
            "SUGGESTION": "Synthetic factory proof: proposals are reviewed.",
        },
    )
    outcome: dict[str, Any] = json.loads(result.stdout)
    assert outcome["ok"] is False
    assert outcome["error"] == (
        "contents denied" if failure in {"createBlob", "createRef"} else "pull requests denied"
    )
    assert outcome["calls"] == expected_calls
    assert outcome["warnings"] == expected_warnings
    assert outcome["branchCreated"] is (failure == "cleanup")
