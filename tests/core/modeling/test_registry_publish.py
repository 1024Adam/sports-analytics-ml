"""Atomic, validated model-bundle publication (`ModelRegistry.save_bundle`)."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
from pathlib import Path

import polars as pl
import pytest

from sports_ml.core.modeling.registry import ArtifactIntegrityError, ModelRegistry

TRAIN_DF = pl.DataFrame({"game_date": ["2024-10-10", "2024-10-12"], "f": [1.0, 2.0]})


class _Model:
    def __init__(self, tag: str) -> None:
        self.tag = tag


class _Unpicklable:
    def __reduce__(self) -> tuple[object, ...]:
        raise RuntimeError("cannot serialize")


def _save(
    registry: ModelRegistry,
    tag: str,
    *,
    stage2: object | None = None,
    require_stage2: bool = False,
    version: str = "v1",
) -> Path:
    return registry.save_bundle(
        sport="hockey",
        model_version=version,
        stage1_model=_Model(tag),
        stage1_train_df=TRAIN_DF,
        stage1_feature_columns=["f"],
        validation_metrics={"log_loss": 0.6},
        stage2_model=stage2,
        stage2_train_df=TRAIN_DF if stage2 is not None else None,
        stage2_feature_columns=["f"] if stage2 is not None else None,
        require_stage2=require_stage2,
    )


def _latest_tag(registry: ModelRegistry) -> str:
    loaded = ModelRegistry.load_bundle(registry.artifacts_dir / "hockey" / "latest")
    return str(loaded.stage1_model.tag)


def _no_staging_left(registry: ModelRegistry) -> bool:
    return not [p for p in (registry.artifacts_dir / "hockey").iterdir() if p.name.startswith(".")]


def test_stage1_only_save_does_not_leave_stale_stage2(tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path)
    _save(registry, "old", stage2=_Model("s2"))
    _save(registry, "new")

    for name in ("v1", "latest"):
        bundle = tmp_path / "hockey" / name
        assert not (bundle / "stage2_model.pkl").exists()
        loaded = ModelRegistry.load_bundle(bundle)
        assert loaded.stage1_model.tag == "new"
        assert loaded.stage2_model is None
        assert loaded.metadata.stage2_schema_sha256 is None
    assert _no_staging_left(registry)


def test_serialization_failure_keeps_previous_bundle_loadable(tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path)
    _save(registry, "old", stage2=_Model("s2"))

    with pytest.raises(RuntimeError, match="cannot serialize"):
        _save(registry, "new", stage2=_Unpicklable())

    loaded = ModelRegistry.load_bundle(tmp_path / "hockey" / "latest")
    assert loaded.stage1_model.tag == "old"
    assert loaded.stage2_model is not None
    assert ModelRegistry.load_bundle(tmp_path / "hockey" / "v1").stage1_model.tag == "old"
    assert _no_staging_left(registry)


def test_publication_failure_restores_versioned_and_latest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = ModelRegistry(tmp_path)
    _save(registry, "old", stage2=_Model("s2"))

    real_replace = os.replace
    calls = {"n": 0}

    def flaky_replace(src: str | Path, dst: str | Path) -> None:
        calls["n"] += 1
        # Calls: v1->backup, new->v1, latest->backup, new->latest (the failing one).
        if calls["n"] == 4:
            raise OSError("disk full")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", flaky_replace)
    with pytest.raises(OSError, match="disk full"):
        _save(registry, "new", stage2=_Model("s2-new"))
    monkeypatch.undo()

    for name in ("v1", "latest"):
        loaded = ModelRegistry.load_bundle(tmp_path / "hockey" / name)
        assert loaded.stage1_model.tag == "old"
        assert loaded.stage2_model is not None
        assert loaded.stage2_model.tag == "s2"
    assert _no_staging_left(registry)

    _save(registry, "recovered", stage2=_Model("s2-recovered"))
    assert _latest_tag(registry) == "recovered"


def test_require_stage2_refuses_stage1_only_and_keeps_previous(tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path)
    _save(registry, "old", stage2=_Model("s2"))

    with pytest.raises(ValueError, match="Stage 2 was required"):
        _save(registry, "new", require_stage2=True)

    assert _latest_tag(registry) == "old"
    assert ModelRegistry.load_bundle(tmp_path / "hockey" / "latest").stage2_model is not None


def test_required_stage2_bundle_carries_fingerprint(tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path)
    bundle = _save(registry, "new", stage2=_Model("s2"), require_stage2=True)

    loaded = ModelRegistry.load_bundle(bundle)
    assert loaded.stage2_model is not None
    assert loaded.metadata.stage2_schema_sha256 is not None
    assert loaded.metadata.stage2_feature_columns == ["f"]


def test_metadata_records_the_sha256_of_every_pickle(tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path)
    bundle = _save(registry, "new", stage2=_Model("s2"))
    meta = ModelRegistry.load_bundle(bundle).metadata
    assert (
        meta.stage1_model_sha256
        == hashlib.sha256((bundle / "stage1_model.pkl").read_bytes()).hexdigest()
    )
    assert (
        meta.stage2_model_sha256
        == hashlib.sha256((bundle / "stage2_model.pkl").read_bytes()).hexdigest()
    )

    stage1_only = ModelRegistry.load_bundle(_save(registry, "solo", version="solo")).metadata
    assert stage1_only.stage1_model_sha256 is not None and stage1_only.stage2_model_sha256 is None


_EXECUTED: list[str] = []


def _mark_executed() -> None:
    _EXECUTED.append("ran")


class _RunsOnLoad:
    """Unpickling calls `_mark_executed`, standing in for arbitrary code execution."""

    def __reduce__(self) -> tuple[object, ...]:
        return (_mark_executed, ())


@pytest.mark.parametrize("stage", ["stage1", "stage2"])
def test_tampered_pickle_is_rejected_before_it_is_unpickled(tmp_path: Path, stage: str) -> None:
    _EXECUTED.clear()
    registry = ModelRegistry(tmp_path)
    bundle = _save(registry, "good", stage2=_Model("s2"))
    (bundle / f"{stage}_model.pkl").write_bytes(pickle.dumps(_RunsOnLoad()))

    with pytest.raises(ArtifactIntegrityError, match="does not match the SHA-256"):
        ModelRegistry.load_bundle(bundle)
    assert _EXECUTED == []


def test_bundle_without_recorded_hashes_is_refused(tmp_path: Path) -> None:
    _EXECUTED.clear()
    registry = ModelRegistry(tmp_path)
    bundle = _save(registry, "good")
    meta_path = bundle / "metadata.json"
    legacy = json.loads(meta_path.read_text(encoding="utf-8"))
    legacy.pop("stage1_model_sha256")
    legacy.pop("stage2_model_sha256")
    meta_path.write_text(json.dumps(legacy), encoding="utf-8")
    (bundle / "stage1_model.pkl").write_bytes(pickle.dumps(_RunsOnLoad()))

    with pytest.raises(ArtifactIntegrityError, match="no recorded SHA-256"):
        ModelRegistry.load_bundle(bundle)
    assert _EXECUTED == []


def test_stage2_pickle_cannot_be_added_or_removed_after_publication(tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path)
    stage1_only = _save(registry, "solo", version="solo")
    (stage1_only / "stage2_model.pkl").write_bytes(pickle.dumps(_Model("injected")))
    with pytest.raises(ArtifactIntegrityError, match="no recorded SHA-256"):
        ModelRegistry.load_bundle(stage1_only)

    with_stage2 = _save(registry, "full", stage2=_Model("s2"), version="full")
    (with_stage2 / "stage2_model.pkl").unlink()
    with pytest.raises(ArtifactIntegrityError, match="stage2_model.pkl is missing"):
        ModelRegistry.load_bundle(with_stage2)
