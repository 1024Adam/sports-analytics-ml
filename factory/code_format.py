"""Apply safe Ruff fixes and formatting to the materialized proposal files."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

from factory.issue_source import validate_targets
from factory.provider import FactoryStop


def format_candidate(root: Path, targets: tuple[str, ...]) -> None:
    paths = [root / target for target in targets if target.endswith(".py")]
    if not paths:
        print("No Python targets; nothing to format.")
        return
    try:
        for path in paths:
            ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError:
        print("Skipping formatting because the proposal has invalid syntax.")
        return
    check = subprocess.run(
        [
            "uv",
            "run",
            "ruff",
            "check",
            "--config",
            str(root / "pyproject.toml"),
            "--fix",
            "--no-unsafe-fixes",
            *(str(path) for path in paths),
        ],
        capture_output=True,
        check=False,
    )
    if check.returncode not in (0, 1):
        raise FactoryStop("Safe proposal lint fixes failed")
    result = subprocess.run(
        [
            "uv",
            "run",
            "ruff",
            "format",
            "--config",
            str(root / "pyproject.toml"),
            *(str(path) for path in paths),
        ],
        capture_output=True,
        check=False,
    )
    if result.returncode:
        raise FactoryStop("Safe proposal formatting failed")
    if check.returncode == 1:
        print("Ruff fixes applied; lint issues remain.")


if __name__ == "__main__":
    if sys.argv[1:] == ["format"]:
        try:
            format_candidate(
                Path.cwd(), validate_targets(json.loads(os.environ["FACTORY_TARGETS"]))
            )
        except (FactoryStop, KeyError, ValueError) as error:
            raise SystemExit(f"Factory stopped: {error}") from error
    else:
        raise SystemExit("Unsupported operation")
