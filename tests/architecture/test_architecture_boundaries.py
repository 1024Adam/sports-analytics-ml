"""Dependency-direction guardrails: ``core`` <- ``sports/<sport>`` <- ``cli``."""

from __future__ import annotations

import ast
from collections.abc import Callable
from pathlib import Path

import pytest

PACKAGE = "sports_ml"
SRC_ROOT = Path(__file__).resolve().parents[2] / "src" / PACKAGE
CLI_LAYER_MODULES = frozenset({"cli"})


def _module_name(path: Path) -> str:
    parts = list(path.relative_to(SRC_ROOT.parent).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _imported_modules(path: Path) -> set[str]:
    """Return absolute dotted names of every module (and imported submodule) a file imports."""
    module = _module_name(path)
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    imported: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base_parts = package.split(".")
                base_parts = base_parts[: len(base_parts) - (node.level - 1)]
                base = ".".join([*base_parts, node.module] if node.module else base_parts)
            else:
                base = node.module or ""
            imported.add(base)
            imported.update(f"{base}.{alias.name}" for alias in node.names)
    return {name for name in imported if name == PACKAGE or name.startswith(f"{PACKAGE}.")}


def _is_within(name: str, prefix: str) -> bool:
    return name == prefix or name.startswith(f"{prefix}.")


def _violations(subtree: str, forbidden: Callable[[Path, str], bool]) -> list[str]:
    found: list[str] = []
    for path in sorted((SRC_ROOT / subtree).rglob("*.py")):
        rel = path.relative_to(SRC_ROOT.parent)
        found.extend(
            f"{rel} imports {name}"
            for name in sorted(_imported_modules(path))
            if forbidden(path, name)
        )
    return found


def _sport_of(path: Path) -> str:
    return path.relative_to(SRC_ROOT / "sports").parts[0]


def test_core_never_imports_sports_or_cli() -> None:
    def forbidden(_path: Path, name: str) -> bool:
        return _is_within(name, f"{PACKAGE}.sports") or any(
            _is_within(name, f"{PACKAGE}.{layer}") for layer in CLI_LAYER_MODULES
        )

    assert _violations("core", forbidden) == []


@pytest.mark.parametrize("family", ["features", "modeling"])
def test_core_features_and_modeling_never_import_watchlist(family: str) -> None:
    def forbidden(_path: Path, name: str) -> bool:
        return _is_within(name, f"{PACKAGE}.core.watchlist")

    assert _violations(f"core/{family}", forbidden) == []


def test_core_layout_is_one_level_of_subpackages() -> None:
    core = SRC_ROOT / "core"
    root_modules = {p.stem for p in core.glob("*.py")}
    assert root_modules == {"__init__", "contracts", "errors", "formatting", "reporting"}
    subpackages = {p.name for p in core.iterdir() if p.is_dir() and p.name != "__pycache__"}
    assert subpackages == {"data", "features", "market", "modeling", "watchlist"}
    for sub in subpackages:
        assert not [p for p in (core / sub).iterdir() if p.is_dir() and p.name != "__pycache__"]


def test_sports_never_import_cli_layer() -> None:
    def forbidden(_path: Path, name: str) -> bool:
        return any(_is_within(name, f"{PACKAGE}.{layer}") for layer in CLI_LAYER_MODULES)

    assert _violations("sports", forbidden) == []


def test_sport_plugins_never_import_other_sport_plugins() -> None:
    def forbidden(path: Path, name: str) -> bool:
        prefix = f"{PACKAGE}.sports."
        if not name.startswith(prefix):
            return False
        other = name[len(prefix) :].split(".")[0]
        # Shared modules directly under sports/ (e.g. sports/watchlist.py) are not plugins.
        is_plugin = (SRC_ROOT / "sports" / other).is_dir()
        return is_plugin and other != _sport_of(path)

    sport_dirs = [p for p in (SRC_ROOT / "sports").iterdir() if p.is_dir()]
    assert sport_dirs, "expected at least one sport plugin package"
    found: list[str] = []
    for sport_dir in sport_dirs:
        found.extend(_violations(f"sports/{sport_dir.name}", forbidden))
    assert found == []


REQUIRED_SPORT_ROOT_FILES = {
    "__init__.py",
    "adapter.py",
    "plugin.py",
    "reporting.py",
    "service.py",
    "watchlist.py",
}
OPTIONAL_SPORT_ROOT_FILES = {"ingestion_steps.py", "ids.py", "innings.py"}
MAX_LOOSE_MODULES = 9


def _sport_packages() -> list[Path]:
    return sorted(p for p in (SRC_ROOT / "sports").iterdir() if (p / "plugin.py").exists())


def test_every_sport_follows_the_standard_root_layout() -> None:
    sports = _sport_packages()
    assert {p.name for p in sports} >= {"hockey", "soccer", "baseball", "football"}
    for sport in sports:
        root_files = {p.name for p in sport.glob("*.py")}
        has_constants = (
            "constants.py" in root_files or (sport / "constants" / "__init__.py").exists()
        )
        assert has_constants, f"{sport.name}: missing constants module or package"
        missing = REQUIRED_SPORT_ROOT_FILES - root_files
        assert not missing, f"{sport.name}: missing root files {sorted(missing)}"
        extra = (
            root_files - REQUIRED_SPORT_ROOT_FILES - OPTIONAL_SPORT_ROOT_FILES - {"constants.py"}
        )
        assert not extra, f"{sport.name}: unexpected root modules {sorted(extra)}"


def test_sport_subfolders_have_few_loose_modules() -> None:
    crowded: list[str] = []
    for sport in _sport_packages():
        for folder in ("models", "features", "ingestion"):
            loose = [p for p in (sport / folder).glob("*.py") if p.name != "__init__.py"]
            if len(loose) > MAX_LOOSE_MODULES:
                crowded.append(f"{sport.name}/{folder} ({len(loose)} modules)")
    assert crowded == []
