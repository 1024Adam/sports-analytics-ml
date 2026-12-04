"""Offline tests for sports-ML CI change selection."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / ".github" / "scripts" / "ci_path_selection.py"


def _git(repository: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repository), *arguments],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


@pytest.fixture
def commit_range(tmp_path: Path) -> tuple[Path, str]:
    repository = tmp_path / "repo"
    repository.mkdir()
    _git(repository, "init", "--quiet")
    _git(repository, "config", "user.email", "ci-test@example.com")
    _git(repository, "config", "user.name", "CI Test")
    (repository / "README.md").write_text("baseline\n", encoding="utf-8")
    _git(repository, "add", "README.md")
    _git(repository, "commit", "--quiet", "-m", "baseline")
    return repository, _git(repository, "rev-parse", "HEAD")


def _run_selector(
    repository: Path,
    base_sha: str,
    head_sha: str,
    event_name: str = "push",
) -> str:
    output_path = repository / "github-output"
    output_path.unlink(missing_ok=True)
    environment = os.environ | {
        "BASE_SHA": base_sha,
        "HEAD_SHA": head_sha,
        "EVENT_NAME": event_name,
        "GITHUB_OUTPUT": str(output_path),
    }
    subprocess.run(
        [sys.executable, str(SCRIPT)],
        check=True,
        capture_output=True,
        text=True,
        env=environment,
        cwd=repository,
    )
    return output_path.read_text(encoding="utf-8").strip()


def _commit_changes(repository: Path) -> str:
    _git(repository, "add", "-A")
    _git(repository, "commit", "--quiet", "-m", "change")
    return _git(repository, "rev-parse", "HEAD")


def test_documentation_only_changes_skip_quality_gate(commit_range: tuple[Path, str]) -> None:
    repository, base_sha = commit_range
    (repository / "docs").mkdir()
    (repository / "docs" / "guide.md").write_text("docs\n", encoding="utf-8")
    head_sha = _commit_changes(repository)

    assert _run_selector(repository, base_sha, head_sha) == "run_quality_gate=false"


def test_relevant_only_changes_run_quality_gate(commit_range: tuple[Path, str]) -> None:
    repository, base_sha = commit_range
    (repository / "src").mkdir()
    (repository / "src" / "module.py").write_text("VALUE = 1\n", encoding="utf-8")
    head_sha = _commit_changes(repository)

    assert _run_selector(repository, base_sha, head_sha) == "run_quality_gate=true"


def test_pull_request_changes_run_quality_gate(commit_range: tuple[Path, str]) -> None:
    repository, base_sha = commit_range
    (repository / "src").mkdir()
    (repository / "src" / "module.py").write_text("VALUE = 1\n", encoding="utf-8")
    head_sha = _commit_changes(repository)

    assert (
        _run_selector(repository, base_sha, head_sha, event_name="pull_request")
        == "run_quality_gate=true"
    )


def test_mixed_changes_run_quality_gate(
    commit_range: tuple[Path, str],
) -> None:
    repository, base_sha = commit_range
    (repository / "src").mkdir()
    (repository / "src" / "module.py").write_text("VALUE = 1\n", encoding="utf-8")
    (repository / "docs").mkdir()
    (repository / "docs" / "guide.md").write_text("docs\n", encoding="utf-8")
    head_sha = _commit_changes(repository)

    assert _run_selector(repository, base_sha, head_sha) == "run_quality_gate=true"


@pytest.mark.parametrize(
    "path",
    ("data/raw.csv", "artifacts/model.bin", "cache/features.parquet"),
)
def test_hygiene_sensitive_changes_run_quality_gate(
    commit_range: tuple[Path, str],
    path: str,
) -> None:
    repository, base_sha = commit_range
    changed_file = repository / path
    changed_file.parent.mkdir(parents=True, exist_ok=True)
    changed_file.write_bytes(b"tracked fixture\n")
    head_sha = _commit_changes(repository)

    assert _run_selector(repository, base_sha, head_sha) == "run_quality_gate=true"


def test_renamed_and_deleted_relevant_files_run_quality_gate(
    commit_range: tuple[Path, str],
) -> None:
    repository, base_sha = commit_range
    (repository / "src").mkdir()
    (repository / "src" / "module.py").write_text("VALUE = 1\n", encoding="utf-8")
    _git(repository, "add", "src/module.py")
    _git(repository, "commit", "--quiet", "-m", "add module")
    rename_base = _git(repository, "rev-parse", "HEAD")
    (repository / "docs").mkdir()
    _git(repository, "mv", "src/module.py", "docs/module.md")
    rename_head = _commit_changes(repository)
    (repository / "src" / "delete_me.py").write_text("VALUE = 2\n", encoding="utf-8")
    delete_base = _commit_changes(repository)
    (repository / "src" / "delete_me.py").unlink()
    delete_head = _commit_changes(repository)

    assert _run_selector(repository, rename_base, rename_head) == "run_quality_gate=true"
    assert _run_selector(repository, delete_base, delete_head) == "run_quality_gate=true"


def test_unavailable_diff_fails_safe_to_full_gate(commit_range: tuple[Path, str]) -> None:
    repository, _ = commit_range

    assert _run_selector(repository, "missing-base", "missing-head") == "run_quality_gate=true"
