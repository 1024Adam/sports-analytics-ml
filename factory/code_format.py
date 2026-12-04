"""Apply safe Ruff fixes and formatting to a proposal in an isolated container."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

from factory.provider import FactoryStop

TARGETS = (
    "src/sports_ml/core/market/fractional_odds.py",
    "tests/core/market/test_fractional_odds.py",
)


def format_candidate(root: Path) -> None:
    paths = [root / target for target in TARGETS]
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
            "/workspace/pyproject.toml",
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
            "/workspace/pyproject.toml",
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
        format_candidate(Path("/output"))
    else:
        raise SystemExit("Unsupported operation")
