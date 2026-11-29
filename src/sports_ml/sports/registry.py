"""Sport plugin registry (`sports/registry.py`).

Lives in `sports/` (not `core/`) so the dependency direction `core <- sports <- cli` holds. The
built-in plugins register lazily on first lookup; tests and downstream code may `register_plugin`
additional sports without touching the CLI.
"""

from __future__ import annotations

import importlib

from sports_ml.core.errors import UserInputError
from sports_ml.sports.plugin import SportPlugin

BUILTIN_SPORTS: tuple[str, ...] = ("hockey", "soccer", "baseball", "football")

_PLUGINS: dict[str, SportPlugin] = {}
_BUILTINS_LOADED = False


def register_plugin(plugin: SportPlugin) -> None:
    """Register (or replace) the plugin for `plugin.slug`."""
    _load_builtins()
    _PLUGINS[plugin.slug] = plugin


def unregister_plugin(slug: str) -> None:
    """Remove a registered plugin (no-op when absent)."""
    _PLUGINS.pop(slug, None)


def _load_builtins() -> None:
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    _BUILTINS_LOADED = True
    for sport in BUILTIN_SPORTS:
        module = importlib.import_module(f"sports_ml.sports.{sport}.plugin")
        _PLUGINS.setdefault(sport, module.PLUGIN)


def available_sports() -> list[str]:
    """Slugs of every registered plugin (built-ins first, in registration order)."""
    _load_builtins()
    return list(_PLUGINS)


def get_plugin(sport: str) -> SportPlugin:
    """Resolve `--sport` to its plugin, raising `UserInputError` for unknown sports."""
    _load_builtins()
    slug = sport.strip().lower()
    plugin = _PLUGINS.get(slug)
    if plugin is None:
        active = ", ".join(f"'{name}'" for name in _PLUGINS)
        raise UserInputError(f"Unsupported sport '{sport}'. Active plugins: {active}.")
    return plugin
