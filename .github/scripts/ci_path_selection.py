"""Select whether a change needs the sports-ML quality gate."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Sequence
from pathlib import Path

RELEVANT_PREFIXES = ("src/", "tests/", "data/", "artifacts/")
DOCUMENTATION_PREFIXES = (
    "docs/",
    "factory/",
    ".github/skills/",
    ".github/agents/",
    ".github/ISSUE_TEMPLATE/",
)
RELEVANT_FILES = {
    ".github/workflows/ci.yml",
    ".python-version",
    "mypy.ini",
    "pyproject.toml",
    "pytest.ini",
    "ruff.toml",
    ".ruff.toml",
    "setup.cfg",
    "tox.ini",
    "uv.toml",
    "uv.lock",
}
DOCUMENTATION_FILES = {
    ".github/pull_request_template.md",
    "CONTRIBUTING.md",
    "README.md",
}
FORBIDDEN_SUFFIXES = {".joblib", ".parquet", ".pkl"}


def should_run_quality_gate(changed_paths: Sequence[str] | None) -> bool:
    """Return whether changed paths require application checks; unknown changes run them."""
    if changed_paths is None:
        return True

    for path in changed_paths:
        normalized = path.replace("\\", "/").removeprefix("./")
        if (
            normalized in RELEVANT_FILES
            or normalized.startswith(RELEVANT_PREFIXES)
            or normalized.endswith(tuple(FORBIDDEN_SUFFIXES))
            or Path(normalized).parent == Path(".")
            and Path(normalized).name.startswith("requirements")
            and Path(normalized).suffix in {".in", ".txt"}
        ):
            return True
        if normalized in DOCUMENTATION_FILES or normalized.startswith(DOCUMENTATION_PREFIXES):
            continue
        if normalized == ".github/workflows/factory-ci.yml":
            continue
        if normalized.endswith((".md", ".rst", ".txt")):
            continue
        return True
    return False


def get_changed_paths(
    base_sha: str | None,
    head_sha: str | None,
    event_name: str,
    repository: Path,
) -> list[str] | None:
    """Return both sides of renames, or None when Git cannot determine the diff."""
    if not base_sha or not head_sha or set(base_sha) == {"0"}:
        return None

    revisions = (
        [f"{base_sha}...{head_sha}"] if event_name == "pull_request" else [base_sha, head_sha]
    )
    command = [
        "git",
        "-C",
        str(repository),
        "diff",
        "--name-only",
        "-z",
        "--no-renames",
        *revisions,
    ]
    try:
        result = subprocess.run(command, check=True, capture_output=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return [os.fsdecode(path) for path in result.stdout.split(b"\0") if path]


def main() -> None:
    changed_paths = get_changed_paths(
        os.environ.get("BASE_SHA"),
        os.environ.get("HEAD_SHA"),
        os.environ.get("EVENT_NAME", ""),
        Path.cwd(),
    )
    run_gate = should_run_quality_gate(changed_paths)
    if changed_paths is None:
        print("::warning::Unable to determine changed paths; running the full quality gate.")

    output = f"run_quality_gate={'true' if run_gate else 'false'}"
    output_path = os.environ.get("GITHUB_OUTPUT")
    if output_path:
        with Path(output_path).open("a", encoding="utf-8") as output_file:
            output_file.write(f"{output}\n")
    else:
        print(output)


if __name__ == "__main__":
    main()
