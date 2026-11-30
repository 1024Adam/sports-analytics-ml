"""Experimental, validated cross-process hockey prediction inputs."""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import tempfile
import uuid
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from importlib.metadata import version
from pathlib import Path
from typing import Any

import polars as pl

from sports_ml.config import Settings
from sports_ml.core.data.locks import file_lock
from sports_ml.core.data.tables import write_gold_tables, write_parquet_atomic
from sports_ml.core.modeling.context import input_signature
from sports_ml.core.modeling.registry import ModelMetadata, ModelRegistry, SchemaMismatchError

Bundle = tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]
_LOG = logging.getLogger(__name__)
_FRAME_NAMES = ("stage1", "stage2", "team", "goalie")
_SILVER_NAMES = (
    "games.parquet",
    "team_game_logs.parquet",
    "skater_game_logs.parquet",
    "goalie_game_logs.parquet",
    "team_pbp_micro_logs.parquet",
    "skater_pbp_micro_logs.parquet",
)
_CACHE_VERSION = 2


@contextmanager
def _snapshot(silver: Path) -> Iterator[None]:
    with ExitStack() as stack:
        stack.enter_context(file_lock(silver / ".hockey-snapshot"))
        for name in sorted(_SILVER_NAMES):
            stack.enter_context(file_lock(silver / name))
        yield


def _signatures(paths: list[Path]) -> dict[str, str | None]:
    return {path: digest for path, _mtime, _size, digest in input_signature(paths)}


def _provenance(settings: Settings, metadata: ModelMetadata) -> dict[str, Any]:
    silver = settings.paths.silver_dir / "hockey"
    package = Path(__file__).resolve().parents[4]
    return {
        "version": _CACHE_VERSION,
        "silver": _signatures([silver / name for name in _SILVER_NAMES]),
        "source": _signatures(sorted(package.rglob("*.py"))),
        "settings": settings.model_dump(mode="json", exclude={"paths"}),
        "python": sys.version,
        "dependencies": {
            name: version(name)
            for name in ("polars", "numpy", "scipy", "scikit-learn", "lightgbm", "pyarrow")
        },
        "schema": [metadata.schema_sha256, metadata.stage2_schema_sha256],
        "models": [metadata.stage1_model_sha256, metadata.stage2_model_sha256],
    }


def _generation_paths(directory: Path, generation: str) -> list[Path]:
    return [directory / f"{generation}-{name}.parquet" for name in _FRAME_NAMES]


def _read_bundle(
    directory: Path, provenance: dict[str, Any], metadata: ModelMetadata
) -> Bundle | None:
    manifest_path = directory / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        _LOG.warning("Invalid hockey prediction cache manifest: %s", exc)
        return None
    if not isinstance(manifest, dict):
        _LOG.warning("Invalid hockey prediction cache manifest structure")
        return None
    if manifest.get("provenance") != provenance:
        return None
    generation = manifest.get("generation")
    if not isinstance(generation, str) or re.fullmatch(r"[0-9a-f]{32}", generation) is None:
        _LOG.warning("Invalid hockey prediction cache generation")
        return None
    paths = _generation_paths(directory, generation)
    if _signatures(paths) != manifest.get("frames"):
        _LOG.warning("Hockey prediction cache frames are missing or have changed")
        return None
    try:
        stage1, stage2, team, goalie = (pl.read_parquet(path) for path in paths)
        if stage1.is_empty():
            _LOG.warning("Hockey prediction cache has an empty Stage 1 frame")
            return None
        ModelRegistry.validate_features(stage1, metadata, stage=1, enforce_column_order=True)
        if not stage2.is_empty() and metadata.stage2_schema_sha256 is not None:
            ModelRegistry.validate_features(stage2, metadata, stage=2, enforce_column_order=True)
        return stage1, stage2, team, goalie
    except (FileNotFoundError, pl.exceptions.PolarsError, SchemaMismatchError) as exc:
        _LOG.warning("Invalid hockey prediction cache frames: %s", exc)
        return None


def _write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    fd, name = tempfile.mkstemp(prefix=".manifest.", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as output:
            json.dump(manifest, output, sort_keys=True, separators=(",", ":"))
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _publish(directory: Path, provenance: dict[str, Any], bundle: Bundle) -> None:
    generation = uuid.uuid4().hex
    paths = _generation_paths(directory, generation)
    for frame, path in zip(bundle, paths, strict=True):
        write_parquet_atomic(frame, path)
    _write_manifest(
        directory / "manifest.json",
        {"generation": generation, "provenance": provenance, "frames": _signatures(paths)},
    )
    for path in directory.glob("*.parquet"):
        if (
            re.fullmatch(r"[0-9a-f]{32}-(stage1|stage2|team|goalie)\.parquet", path.name)
            and path not in paths
        ):
            path.unlink()


def cached_prediction_bundle(
    settings: Settings, metadata: ModelMetadata, build: Callable[[Settings], Bundle]
) -> Bundle:
    """Reuse an intact generation from a coordinated Silver snapshot or rebuild it."""
    silver = settings.paths.silver_dir / "hockey"
    gold = settings.paths.gold_dir / "hockey"
    directory = gold / ".prediction-bundle"
    directory.mkdir(parents=True, exist_ok=True)
    with _snapshot(silver), file_lock(directory):
        provenance = _provenance(settings, metadata)
        bundle = _read_bundle(directory, provenance, metadata)
        if bundle is not None:
            stage1, stage2, _, _ = bundle
            tables = {"stage1_game_features.parquet": stage1}
            if not stage2.is_empty():
                tables["stage2_player_features.parquet"] = stage2
            write_gold_tables(gold, tables)
            return bundle
        bundle = build(settings)
        if provenance != _provenance(settings, metadata):
            raise RuntimeError("Hockey prediction inputs changed during feature construction")
        _publish(directory, provenance, bundle)
        return bundle
