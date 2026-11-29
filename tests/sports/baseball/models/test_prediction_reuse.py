"""Baseball run-scoped prediction inputs: Gold and Silver tables are loaded once per run."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pytest

from sports_ml.config import Settings
from sports_ml.sports.baseball.models import build_and_persist_baseball_gold_features
from tests.fixtures.baseball import build_baseball_predictor
from tests.golden.digest import digest

_BUILD_TARGET = (
    "sports_ml.sports.baseball.models.predictor.predictor.build_and_persist_baseball_gold_features"
)
_KW: dict[str, Any] = {"offline": True, "persist_ledger": False}


def test_doubleheader_slate_and_watched_teams_share_one_input_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    predictor = build_baseball_predictor(tmp_path)
    calls: list[int] = []

    def counting(settings: Settings, *, league: str = "all") -> Any:
        calls.append(1)
        return build_and_persist_baseball_gold_features(settings, league=league)

    monkeypatch.setattr(_BUILD_TARGET, counting)

    def run(p: Any) -> dict[str, Any]:
        return {
            "doubleheader": [m.model_dump() for m in p.predict_date(date(2025, 5, 3), **_KW)],
            "LAD": [m.model_dump() for m in p.predict_team_next_games("LAD", 2, **_KW)],
            "SDP": [
                m.model_dump()
                for m in p.predict_team_next_games("SDP", 2, include_players=True, **_KW)
            ],
        }

    shared = run(predictor)
    assert len(calls) == 1

    fresh = run(build_baseball_predictor(tmp_path / "other"))
    assert digest(shared) == digest(fresh)
