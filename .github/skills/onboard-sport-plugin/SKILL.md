---
name: onboard-sport-plugin
description: "Use when: designing or scaffolding a new sport plugin (such as Baseball MLB in sports/baseball/ or Golf PGA in sports/golf/) onto the sport-agnostic core engine (src/sports_ml/core/)."
argument-hint: "Sport name (e.g., baseball / mlb, golf / pga) to design or scaffold..."
user-invocable: true
disable-model-invocation: false
---

# Onboard New Sport Plugin Playbook

## When to Use
- When extending `sports-analytics-ml` beyond NHL Hockey to a new sport such as **Soccer (EPL)**, **Baseball (MLB)**, or **Golf (PGA)**.
- Use with `sports-ml-architect` when designing the new sport's data/feature spec in `docs/`, or with `sports-ml-developer` when scaffolding `src/sports_ml/sports/<sport>/`.

---

## 1. Pre-Onboarding Core Compatibility Check
Verify which competition topology and exposure basis the new sport uses in `src/sports_ml/core/` (`contracts.py` and `features/`; sport-agnostic code belongs in the matching subpackage: `features/`, `modeling/`, `market/`, `data/`, `watchlist/`):

| Sport | Topology (`contracts.py`) | Temporal Ordering Key | Exposure Basis (`pregame_exposure_rate`) | Specialist / Venue Hooks |
| :--- | :--- | :--- | :--- | :--- |
| **Soccer (EPL)** | `head_to_head` (3-way `1X2`: Home Win, Draw, Away Win) | `(start_time_utc, event_seq, event_id)` | Outfield & GK: per 90 min (`scale=90.0`) | Starting Goalkeeper ($\text{GSAA}/90$, $\text{PSxG}-\text{GA}$), Promoted-Club Elo Prior, Set-Piece/Penalty Takers |
| **Baseball (MLB)** | `head_to_head` | `(start_time_utc, event_seq, event_id)` (`event_seq=1,2` for doubleheaders) | Batters: per PA (`scale=1.0`); Pitchers: per 9 IP (`scale=9.0`) | Starting Pitcher ($xFIP$, Stuff+, K-BB%), Bullpen 3-day workload, Ballpark & Weather factors |
| **Golf (PGA)** | `multi_entrant_field` (tournament) & `head_to_head` (matchups) | `(start_time_utc, event_seq, event_id)` (`event_seq=1..4` for Rounds 1–4) | Per 18-hole round (`scale=1.0`) for Strokes Gained (`SG:OTT`, `SG:APP`, `SG:ATG`, `SG:PUTT`) | Course-fit weights (driving distance/accuracy, approach buckets, turf type) & Field Strength |

---

## 2. Standard Plugin Directory Skeleton
Create the plugin under `src/sports_ml/sports/<sport>/` mirroring the current sports (hockey, soccer, baseball, football). The standard root is enforced by `tests/architecture/test_architecture_boundaries.py`; a sport may not import another sport or `sports_ml.cli`, and a `models/`, `features/` or `ingestion/` folder may hold at most 9 loose modules (group families into one-level subpackages such as `models/{predictor,stage1,stage2}/`, `features/{team,player}/`):

```text
src/sports_ml/sports/<sport>/
├── __init__.py
├── plugin.py            # `<Sport>Plugin` implementing the `SportPlugin` protocol; exports `PLUGIN`
├── adapter.py           # Implements SportAdapter protocol from core/contracts.py
├── service.py           # Per-sport ingest / features / train / backtest / predict / score orchestration called by the plugin
├── watchlist.py         # Team resolver + `build_watchlist_adapter`
├── reporting.py         # Rich renderers (receive the injected Console; never import sports_ml.cli)
├── constants.py         # Team/player registries, venue coordinates, park/course factors (or a data-only `constants/` package)
├── ingestion_steps.py   # Optional: ingestion pipeline steps when `service.py` would grow too large
├── ids.py / innings.py  # Optional: small sport-specific ID/unit helpers (the only other allowed root modules)
├── ingestion/
│   ├── api_client.py    # Cached HTTP client (e.g., MLB StatsAPI / Baseball Savant / PGA feeds)
│   ├── lineups.py       # 2-Tier live pre-event starters/lineups/tee-times & injury resolver
│   ├── health.py        # Source probes returning core.data.health.DataSourceHealthResult
│   └── reconciler.py    # Normalizes raw feeds into data/silver/<sport>/*.parquet
├── features/
│   ├── team/            # Team or golfer rolling efficiency & schedule features
│   ├── specialist.py    # Starting pitcher / bullpen (MLB) or course-fit (PGA) features
│   ├── player/          # Stage 2 individual player stat projection features
│   └── pipeline.py      # Gold Stage 1 / Stage 2 build + odds/market-column firewall
└── models/
    ├── stage1/          # Mandatory calibrated win / tournament finish probabilities
    ├── stage2/          # Optional participant stat projections conditioned on Stage 1
    └── predictor/       # Unified two-stage predictor built on core/modeling/predictor.py
```

---

## 3. Onboarding Checklist
1. **Documentation First**: Create `docs/<sport>-data-and-features.md` defining Silver Parquet schemas, Shrinkage constants $k$, and Stage 1 / Stage 2 targets.
2. **Implement `SportAdapter` and `SportPlugin`**: Implement the `SportPlugin` protocol (`sports/plugin.py`: `ingest`, `refresh_ingest`, `sync_current_season`, `build_features`, `train`, `backtest`, `predict`, `render_predictions`, `score`, `check_sources`, `normalize_league`, plus `slug`, `leagues`, `team_resolver`, `build_watchlist_adapter`) in `sports/<sport>/plugin.py`, delegating to `sports/<sport>/service.py`, and register it by adding the slug to `BUILTIN_SPORTS` in `sports/registry.py` (tests may use `register_plugin`/`unregister_plugin`). The thin `cli/commands/*.py` modules resolve sports through `get_plugin(sport)`, so no CLI edits and no `if sport ==` branches are needed for the new slug (`--sport baseball` or `--sport golf`); `tests/cli/test_plugin_dispatch.py` shows the pattern with a fake plugin. Put anything sport-agnostic in the matching `core/` subpackage instead of copying it between sports.
3. **Mandatory Offline Tests (`tests/sports/<sport>/{models,features,ingestion}/`, plus `test_<sport>_cli_e2e.py` and the odds-firewall test at the sport root)**:
   - Future-Mutation Anti-Leakage test (including MLB doubleheader Game 1 $\rightarrow$ Game 2 or PGA Round $r \rightarrow r+1$).
   - Stage 1 probability sum-to-one test ($\sum P = 1.0$ per game or across tournament field).
   - Stage 2 non-negativity and Stage 1 environment conditioning test.

## Reference Implementation: NFL Football (`sports/football/`)
`sports/football/` is the most complete weekly-cadence template: `plugin.py`, `adapter.py`, `service.py`, `watchlist.py`, `reporting.py`, `ids.py`, `constants/` (data-only package), `ingestion/` (nflverse client with offline cache mode, 2-tier starter resolver, `reconciler/` package), `features/` (`team/`, `qb`, `schedule_context`, `player/`, `pipeline`) and `models/` (`stage1/`, `stage2_player`, `training`, `predictor/`). CLI wiring for a plugin is its `SportPlugin` implementation registered in `sports/registry.py`, which the thin `cli/commands/*` modules dispatch to via `get_plugin(sport)` for `ingest`, `check-sources`, `features build`, `train`, `backtest`, `predict`, and `score-predictions`.
