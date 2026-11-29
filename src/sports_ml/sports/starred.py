"""Starred-teams composition over the plugin registry (`sports/starred.py`).

Per-sport logic lives in `sports/<sport>/starred.py`; this module only wires every registered
plugin's team resolver and predictor adapter into `core.starred`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

from sports_ml.config import Settings
from sports_ml.core.starred import StarredSportAdapter, register_team_resolver
from sports_ml.sports.registry import available_sports, get_plugin


def register_default_team_resolvers() -> None:
    """Idempotently register the team resolver of every registered sport plugin."""
    for slug in available_sports():
        plugin = get_plugin(slug)
        register_team_resolver(plugin.slug, plugin.team_resolver)


def build_starred_adapters(
    settings: Settings,
    *,
    include_players: bool,
    offline: bool,
    sync: Mapping[str, Callable[[], None]],
) -> dict[str, StarredSportAdapter]:
    """Adapters for every registered sport; `sync[sport]` is the live refresh (skipped offline)."""

    def hook(slug: str) -> Callable[[], None]:
        def run() -> None:
            if not offline:
                sync[slug]()

        return run

    return {
        slug: get_plugin(slug).build_starred_adapter(
            settings, include_players=include_players, offline=offline, sync=hook(slug)
        )
        for slug in available_sports()
    }


__all__ = ["build_starred_adapters", "register_default_team_resolvers"]
