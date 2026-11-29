"""Model artifact registry and SHA-256 schema fingerprinting (`core/modeling/registry.py`).

Persists trained model bundles alongside `metadata.json` and validates feature
compatibility prior to inference so silent feature-schema drift is impossible.
"""

from __future__ import annotations

import hashlib
import os
import pickle
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from sports_ml.core.data.locks import file_lock


class SchemaMismatchError(ValueError):
    """Raised when live inference features do not match the saved model schema fingerprint."""


class ArtifactIntegrityError(ValueError):
    """Raised when a model pickle is missing, unexpected, or does not match its recorded SHA-256."""


def sha256_hex(data: bytes) -> str:
    """SHA-256 hex digest of `data`."""
    return hashlib.sha256(data).hexdigest()


def compute_schema_fingerprint(
    feature_columns: Sequence[str],
    feature_dtypes: Mapping[str, str],
) -> str:
    """Compute a deterministic SHA-256 hex digest over ordered `(column, dtype)` pairs."""
    canonical_pairs = [f"{col}:{feature_dtypes.get(col, 'Unknown')}" for col in feature_columns]
    payload = "|".join(canonical_pairs).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def extract_schema_signature(
    df: pl.DataFrame,
    feature_columns: Sequence[str],
) -> tuple[list[str], dict[str, str], str]:
    """Extract ordered feature names, Polars dtype strings, and SHA-256 schema hash from `df`."""
    missing = [col for col in feature_columns if col not in df.columns]
    if missing:
        raise SchemaMismatchError(f"Missing required feature columns in DataFrame: {missing}")

    ordered_cols = list(feature_columns)
    dtypes_map = {col: str(df.schema[col]) for col in ordered_cols}
    sha256_hex = compute_schema_fingerprint(ordered_cols, dtypes_map)
    return ordered_cols, dtypes_map, sha256_hex


def get_current_git_sha() -> str:
    """Return current short git commit SHA or `'unknown'` if unavailable."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=3.0,
        )
        sha = proc.stdout.strip()
        return sha if proc.returncode == 0 and sha else "unknown"
    except Exception:
        return "unknown"


class ModelMetadata(BaseModel):
    """Schema fingerprint, training coverage, and validation metrics for a saved model bundle."""

    model_config = ConfigDict(frozen=True)

    sport: str
    model_version: str
    stage1_feature_columns: list[str]
    stage1_feature_dtypes: dict[str, str]
    schema_sha256: str
    stage2_feature_columns: list[str] = Field(default_factory=list)
    stage2_feature_dtypes: dict[str, str] = Field(default_factory=dict)
    stage2_schema_sha256: str | None = None
    min_event_date: str
    max_event_date: str
    total_events: int
    git_commit_sha: str
    validation_metrics: dict[str, float]
    # SHA-256 of each pickle file, verified by `ModelRegistry.load_bundle` before unpickling.
    stage1_model_sha256: str | None = None
    stage2_model_sha256: str | None = None


@dataclass(frozen=True)
class LoadedModelBundle:
    """Container returned when loading a fingerprinted model bundle from disk."""

    metadata: ModelMetadata
    stage1_model: Any
    stage2_model: Any | None
    bundle_dir: Path


def _read_verified(path: Path, expected_sha256: str | None) -> bytes:
    """Read `path` and return its bytes only if they hash to `expected_sha256`."""
    if expected_sha256 is None:
        raise ArtifactIntegrityError(
            f"'{path.parent}' has no recorded SHA-256 for {path.name} (metadata.json predates "
            "pickle integrity checks); retrain to publish a verifiable bundle."
        )
    data = path.read_bytes()
    actual = sha256_hex(data)
    if actual != expected_sha256:
        raise ArtifactIntegrityError(
            f"{path} does not match the SHA-256 recorded in metadata.json "
            f"(expected {expected_sha256}, got {actual}); refusing to unpickle it."
        )
    return data


class ModelRegistry:
    """Handles saving, loading, and validating fingerprinted model bundles."""

    def __init__(self, artifacts_dir: Path) -> None:
        self.artifacts_dir = artifacts_dir
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

    def save_bundle(
        self,
        *,
        sport: str,
        model_version: str,
        stage1_model: Any,
        stage1_train_df: pl.DataFrame,
        stage1_feature_columns: Sequence[str],
        validation_metrics: Mapping[str, float],
        stage2_model: Any | None = None,
        stage2_train_df: pl.DataFrame | None = None,
        stage2_feature_columns: Sequence[str] | None = None,
        update_latest: bool = True,
        require_stage2: bool = False,
    ) -> Path:
        """Persist `stage1_model`, optional `stage2_model`, and `metadata.json` to `artifacts/`.

        The complete bundle is written to a staging directory and validated (metadata and models
        reload) before it replaces the versioned and `latest` directories. A failure at any point
        leaves the previously published bundles untouched, and a published bundle never mixes
        files from an earlier save (e.g. a stale `stage2_model.pkl`).
        """
        s1_cols, s1_dtypes, s1_sha = extract_schema_signature(
            stage1_train_df, stage1_feature_columns
        )

        if (
            stage2_model is not None
            and stage2_train_df is not None
            and stage2_feature_columns is not None
        ):
            s2_cols, s2_dtypes, s2_sha = extract_schema_signature(
                stage2_train_df, stage2_feature_columns
            )
        elif require_stage2:
            raise ValueError(
                "Stage 2 was required but no trained Stage 2 model with training data and "
                "feature columns was provided; refusing to publish a Stage 1-only bundle."
            )
        else:
            s2_cols, s2_dtypes, s2_sha = [], {}, None

        date_col = (
            "game_date"
            if "game_date" in stage1_train_df.columns
            else ("start_time_utc" if "start_time_utc" in stage1_train_df.columns else None)
        )
        if date_col is not None and not stage1_train_df.is_empty():
            min_date_str = str(stage1_train_df[date_col].min())[:10]
            max_date_str = str(stage1_train_df[date_col].max())[:10]
        else:
            min_date_str = "unknown"
            max_date_str = "unknown"

        metadata = ModelMetadata(
            sport=sport,
            model_version=model_version,
            stage1_feature_columns=s1_cols,
            stage1_feature_dtypes=s1_dtypes,
            schema_sha256=s1_sha,
            stage2_feature_columns=s2_cols,
            stage2_feature_dtypes=s2_dtypes,
            stage2_schema_sha256=s2_sha,
            min_event_date=min_date_str,
            max_event_date=max_date_str,
            total_events=stage1_train_df.height,
            git_commit_sha=get_current_git_sha(),
            validation_metrics={k: float(v) for k, v in validation_metrics.items()},
        )

        sport_dir = self.artifacts_dir / sport
        targets = [sport_dir / model_version]
        if update_latest and model_version != "latest":
            targets.append(sport_dir / "latest")

        stage1_bytes = pickle.dumps(stage1_model)
        stage2_bytes = pickle.dumps(stage2_model) if stage2_model is not None else None
        metadata = metadata.model_copy(
            update={
                "stage1_model_sha256": sha256_hex(stage1_bytes),
                "stage2_model_sha256": (
                    sha256_hex(stage2_bytes) if stage2_bytes is not None else None
                ),
            }
        )

        sport_dir.mkdir(parents=True, exist_ok=True)
        with file_lock(self.artifacts_dir / f".{sport}.publish"):
            # Staging lives beside the targets so the final renames stay on one filesystem.
            staging_root = Path(tempfile.mkdtemp(prefix=".staging-", dir=sport_dir))
            try:
                staged = staging_root / "bundle"
                staged.mkdir()
                (staged / "metadata.json").write_text(
                    metadata.model_dump_json(indent=2), encoding="utf-8"
                )
                (staged / "stage1_model.pkl").write_bytes(stage1_bytes)
                if stage2_bytes is not None:
                    (staged / "stage2_model.pkl").write_bytes(stage2_bytes)

                loaded = self.load_bundle(staged)
                if require_stage2 and (
                    loaded.stage2_model is None or loaded.metadata.stage2_schema_sha256 is None
                ):
                    raise ValueError(
                        "Staged bundle is missing a valid Stage 2 model and fingerprint."
                    )

                replacements: list[tuple[Path, Path]] = []
                for index, target in enumerate(targets):
                    new_dir = staged if index == 0 else staging_root / f"copy-{index}"
                    if index > 0:
                        shutil.copytree(staged, new_dir)
                    replacements.append((target, new_dir))
                self._publish(replacements, staging_root)
            finally:
                shutil.rmtree(staging_root, ignore_errors=True)

        return targets[0]

    @staticmethod
    def _publish(replacements: Sequence[tuple[Path, Path]], staging_root: Path) -> None:
        """Swap each staged directory into place, restoring earlier bundles if any swap fails."""
        swapped: list[tuple[Path, Path | None]] = []
        try:
            for index, (target, new_dir) in enumerate(replacements):
                backup: Path | None = None
                if target.exists():
                    backup = staging_root / f"previous-{index}"
                    os.replace(target, backup)
                try:
                    os.replace(new_dir, target)
                except BaseException:
                    if backup is not None:
                        os.replace(backup, target)
                    raise
                swapped.append((target, backup))
        except BaseException:
            for target, backup in reversed(swapped):
                shutil.rmtree(target, ignore_errors=True)
                if backup is not None:
                    os.replace(backup, target)
            raise

    @staticmethod
    def load_bundle(bundle_dir: str | Path) -> LoadedModelBundle:
        """Load a saved model bundle, verifying each pickle's SHA-256 before unpickling it.

        Pickles execute code on load, so a bundle is only trusted when its `metadata.json` records
        a SHA-256 for every pickle present and the file bytes match. Bundles without recorded
        hashes (saved by older versions) are refused; retrain to publish a new one.
        """
        path = Path(bundle_dir)
        meta_path = path / "metadata.json"
        s1_path = path / "stage1_model.pkl"
        if not meta_path.exists() or not s1_path.exists():
            raise FileNotFoundError(
                f"Model bundle not found in '{path}'. Run 'sports-ml train' first."
            )

        metadata = ModelMetadata.model_validate_json(meta_path.read_text(encoding="utf-8"))
        stage1_model = pickle.loads(_read_verified(s1_path, metadata.stage1_model_sha256))

        s2_path = path / "stage2_model.pkl"
        if s2_path.exists():
            stage2_model = pickle.loads(_read_verified(s2_path, metadata.stage2_model_sha256))
        elif metadata.stage2_model_sha256 is not None:
            raise ArtifactIntegrityError(
                f"'{path}' records a Stage 2 model hash but stage2_model.pkl is missing."
            )
        else:
            stage2_model = None

        return LoadedModelBundle(
            metadata=metadata,
            stage1_model=stage1_model,
            stage2_model=stage2_model,
            bundle_dir=path,
        )

    @staticmethod
    def validate_features(
        df: pl.DataFrame,
        metadata: ModelMetadata,
        *,
        stage: int = 1,
        enforce_column_order: bool = True,
    ) -> None:
        """Verify that `df` matches the ordered columns, dtypes, and SHA-256 fingerprint."""
        expected_cols = (
            metadata.stage1_feature_columns if stage == 1 else metadata.stage2_feature_columns
        )
        expected_dtypes = (
            metadata.stage1_feature_dtypes if stage == 1 else metadata.stage2_feature_dtypes
        )
        expected_sha = metadata.schema_sha256 if stage == 1 else metadata.stage2_schema_sha256

        if not expected_cols or expected_sha is None:
            return

        missing = [col for col in expected_cols if col not in df.columns]
        if missing:
            raise SchemaMismatchError(
                f"Stage {stage} feature schema mismatch — missing columns: {missing}. "
                "Please rebuild features or retrain the model."
            )

        if enforce_column_order:
            present_feature_order = [col for col in df.columns if col in set(expected_cols)]
            if present_feature_order != expected_cols:
                raise SchemaMismatchError(
                    f"Stage {stage} feature column order mismatch: expected {expected_cols}, "
                    f"got {present_feature_order}."
                )

        actual_dtypes = {col: str(df.schema[col]) for col in expected_cols}
        mismatched_dtypes = {
            col: (expected_dtypes[col], actual_dtypes[col])
            for col in expected_cols
            if expected_dtypes.get(col) != actual_dtypes.get(col)
        }
        if mismatched_dtypes:
            raise SchemaMismatchError(f"Stage {stage} feature dtype mismatch: {mismatched_dtypes}.")

        actual_sha = compute_schema_fingerprint(expected_cols, actual_dtypes)
        if actual_sha != expected_sha:
            raise SchemaMismatchError(
                f"Stage {stage} SHA-256 schema fingerprint mismatch: "
                f"expected {expected_sha}, got {actual_sha}."
            )
