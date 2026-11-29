"""Settings, paths and deterministic seed (`tests/test_config.py`)."""

from __future__ import annotations

from pathlib import Path

import pytest

from sports_ml import config
from sports_ml.config import RANDOM_SEED, DataLakePaths, Settings, get_settings


def test_random_seed_is_fixed_and_shared_by_settings() -> None:
    assert RANDOM_SEED == 42
    assert Settings().random_seed == RANDOM_SEED


def test_paths_derive_from_the_root_directory(tmp_path: Path) -> None:
    paths = DataLakePaths(root_dir=tmp_path)
    assert paths.data_dir == tmp_path / "data"
    assert paths.raw_dir == tmp_path / "data" / "raw"
    assert paths.bronze_dir == tmp_path / "data" / "bronze"
    assert paths.silver_dir == tmp_path / "data" / "silver"
    assert paths.gold_dir == tmp_path / "data" / "gold"
    assert paths.predictions_dir == tmp_path / "data" / "predictions"
    assert paths.artifacts_dir == tmp_path / "artifacts"


def test_ensure_dirs_creates_only_that_sports_directories(tmp_path: Path) -> None:
    paths = DataLakePaths(root_dir=tmp_path)
    paths.ensure_dirs(sport="soccer")
    for base in (paths.raw_dir, paths.bronze_dir, paths.silver_dir, paths.gold_dir):
        assert (base / "soccer").is_dir()
        assert not (base / "hockey").exists()
    assert paths.predictions_dir.is_dir()
    assert (paths.artifacts_dir / "soccer").is_dir()
    paths.ensure_dirs(sport="soccer")  # idempotent


def test_root_dir_env_override_and_explicit_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SPORTS_ML_ROOT_DIR", str(tmp_path / "env-root"))
    assert get_settings().paths.root_dir == (tmp_path / "env-root").resolve()
    assert get_settings(root_dir=tmp_path / "explicit").paths.root_dir == tmp_path / "explicit"

    monkeypatch.delenv("SPORTS_ML_ROOT_DIR")
    repo_root = Path(config.__file__).resolve().parents[2]
    assert get_settings().paths.root_dir == repo_root
    assert (repo_root / "pyproject.toml").exists()


def test_settings_are_immutable_with_documented_defaults() -> None:
    settings = get_settings()
    with pytest.raises(ValueError, match="frozen"):
        settings.random_seed = 1
    assert settings.rolling_windows == (5, 10, 25)
    assert 0.0 < settings.ewma_alpha < 1.0
    assert settings.prior_season_weight + settings.league_mean_weight == pytest.approx(1.0)
    assert settings.elo_base_rating == 1500.0
    assert 0.0 <= settings.stage2_reconciliation_gamma <= 1.0
