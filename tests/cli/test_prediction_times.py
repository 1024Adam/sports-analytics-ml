"""All sport renderers display kickoff using the machine's local timezone."""

from __future__ import annotations

from datetime import UTC, date, datetime
from io import StringIO
from zoneinfo import ZoneInfo

import pytest
from pydantic import BaseModel
from rich.console import Console

from sports_ml.cli.render.watchlist import render_today_overview
from sports_ml.core.watchlist.email import compose_email
from sports_ml.sports.baseball.models import BaseballMatchupPrediction
from sports_ml.sports.football.models.predictor import FootballMatchupPrediction
from sports_ml.sports.hockey.models.predictor import MatchupPrediction
from sports_ml.sports.registry import get_plugin
from sports_ml.sports.soccer.models import SoccerMatchupPrediction
from tests.core.test_email_report import _result, _settings


@pytest.mark.parametrize(
    ("sport", "model"),
    [
        ("hockey", MatchupPrediction),
        ("soccer", SoccerMatchupPrediction),
        ("baseball", BaseballMatchupPrediction),
        ("football", FootballMatchupPrediction),
    ],
)
@pytest.mark.parametrize(
    ("machine_timezone", "expected_date", "expected_time"),
    [
        ("America/New_York", "2026-07-14", "8:30 PM EDT"),
        ("UTC", "2026-07-15", "12:30 AM UTC"),
    ],
    indirect=["machine_timezone"],
)
def test_all_sport_prediction_tables_include_machine_local_kickoff(
    sport: str,
    model: type[BaseModel],
    machine_timezone: None,
    expected_date: str,
    expected_time: str,
) -> None:
    prediction = model.model_validate(
        {
            "game_id": 1,
            "game_date": date(2026, 7, 15),
            "match_date": date(2026, 7, 15),
            "start_time_utc": datetime(2026, 7, 15, 0, 30, tzinfo=UTC),
            "home_team": "HOME",
            "away_team": "AWAY",
            "home_win_prob": 0.6,
            "away_win_prob": 0.4,
            "draw_prob": 0.0,
            "home_dnb_prob": 0.6,
            "away_dnb_prob": 0.4,
            "expected_home_goals": 3.0,
            "expected_away_goals": 2.0,
            "expected_home_runs": 3.0,
            "expected_away_runs": 2.0,
            "expected_home_score": 24.0,
            "expected_away_score": 21.0,
            "expected_margin": 3.0,
            "expected_total": 45.0,
            "game_state": "FUT",
            "season": 2026,
            "week": 1,
            "season_type": "REG",
            "home_qb": {"team": "HOME"},
            "away_qb": {"team": "AWAY"},
        }
    )
    output = StringIO()
    get_plugin(sport).render_predictions(
        Console(file=output, width=300), [prediction], verbose=False, show_warnings=False
    )
    rendered = output.getvalue()
    assert "Date / Time (local)" in rendered
    assert f"{expected_date} {expected_time}" in rendered

    output = StringIO()
    get_plugin(sport).render_predictions(
        Console(file=output, width=300),
        [prediction.model_copy(update={"start_time_utc": None})],
        verbose=False,
        show_warnings=False,
    )
    assert "2026-07-15 Unknown" in output.getvalue()


@pytest.mark.parametrize(
    ("machine_timezone", "expected_date", "expected_time"),
    [
        ("America/New_York", "2026-03-14", "11:30 PM EDT"),
        ("UTC", "2026-03-15", "3:30 AM UTC"),
    ],
    indirect=["machine_timezone"],
)
def test_watched_console_and_email_use_the_same_machine_local_time(
    machine_timezone: None, expected_date: str, expected_time: str
) -> None:
    result = _result()
    output = StringIO()
    render_today_overview(Console(file=output, width=300), result, include_players=False)
    message = compose_email(_settings(), result, tz=ZoneInfo("America/New_York"))
    for subtype in ("plain", "html"):
        part = message.get_body(preferencelist=(subtype,))
        assert part is not None
        assert f"{expected_date} {expected_time}" in part.get_content()
        assert "Date / Time (local)" in part.get_content()
    assert f"{expected_date} {expected_time}" in output.getvalue()
    assert "Date / Time (local)" in output.getvalue()
