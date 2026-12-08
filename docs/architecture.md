# System Architecture Blueprint

> **Related Documents**: [NHL Data & Feature Specification](./hockey-data-and-features.md) | [EPL Soccer Data & Feature Specification](./soccer-data-and-features.md) | [MLB & NPB Baseball Data & Feature Specification](./baseball-data-and-features.md) | [NFL Football Data & Feature Specification](./football-data-and-features.md)

## 1. Executive Summary & Design Goals

`sports-analytics-ml` is a modular, leak-free machine learning platform built in **Python 3.11+** using **Polars** and **PyArrow**. It supports **NHL Hockey (`--sport hockey`)**, **EPL Soccer (`--sport soccer`)**, **MLB & NPB Baseball (`--sport baseball --league mlb|npb|all`)**, and **NFL Football (`--sport football --league nfl`)**. The system ingests historical and daily schedule, roster, play-by-play/shot-quality/pitch-tracking, and specialist (goaltending/goalkeeping/starting pitching) data, engineers strictly pre-game temporal features, and executes a **Two-Stage Prediction Pipeline**:

1. **Stage 1 — Game Outcome Model (Mandatory)**: Produces calibrated win probabilities $P(\text{Home Win})$ and $P(\text{Away Win}) = 1 - P(\text{Home Win})$, alongside expected team scoring pace context, evaluated via walk-forward time-series backtesting (**Log Loss**, **Brier Score**, and Expected Calibration Error).
2. **Stage 2 — Player Matchup Stat Projections (Optional)**: On-demand per-player predictions for both teams' active rosters in a matchup (Skaters: expected goals, assists, points, shots on goal, TOI, and point/goal probabilities; Goalies: expected shots against, saves, goals against, save %), conditioned on Stage 1 game environment and opponent strength.

### Core Architectural Tenets
* **Multi-Sport Extensibility**: Sport-agnostic time-series engines (Elo/Glicko ratings, rolling/EWMA transformers, rest/travel schedule calculators, walk-forward splitters, calibration wrappers) live in `src/sports_ml/core/`. Sport-specific ingestion, domain metrics, and roster rules live in `src/sports_ml/sports/<sport>/` (`hockey/`, `soccer/`, `baseball/`, `football/`), each exposed to the CLI through one `SportPlugin` in the plugin registry (§4.3).
* **Zero Data Leakage by Construction**: All feature pipelines enforce a strict temporal firewall—any feature generated for game $g$ starting at timestamp $T_g$ is computed exclusively from games completed at $T < T_g$.
* **Dual Interface (CLI + Python Package)**: Every workflow (ingestion, feature generation, training, backtesting, and matchup prediction) is exposed both as a typed Python API and via the `sports-ml` CLI.

---

## 2. High-Level System Data Flow

```text
┌────────────────────────────────────────────────────────────────────────────┐
│                           EXTERNAL DATA SOURCES                            │
│  • Official NHL Web API (api-web.nhle.com): Schedules, Rosters, Boxscores  │
│  • MoneyPuck CSV Snapshots: 5v5 & All-Situation xG, Corsi, Fenwick, GSAx   │
│  • Pre-Game Lineup & Goalie Feeds (DailyFaceoff): Morning-skate starters,  │
│    projected line combinations, and day-to-day injury/scratch status       │
└─────────────────────────────────────┬──────────────────────────────────────┘
                                      │
                                      ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ 1. INGESTION & STORAGE LAYER (Parquet Medallion Architecture)              │
│  • data/raw/     -> Gzip-compressed HTTP caches (.csv.gz / .json.gz)       │
│  • data/bronze/  -> Normalized Polars schemas (games, team_games, players) │
│  • data/silver/  -> Joined canonical pre-game & post-game entity logs      │
│  • data/gold/    -> Leak-free feature matrices (game_features, player_feat)│
└─────────────────────────────────────┬──────────────────────────────────────┘
                                      │
                                      ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ 2. LEAK-FREE FEATURE ENGINE (Polars LazyFrames + Temporal Shift Guard)     │
│  ┌──────────────────────────────────┐  ┌─────────────────────────────────┐ │
│  │ Core Agnostic Transformers       │  │ Hockey Plugin Transformers      │ │
│  │ • Dynamic Elo (HFA, MOV, Regress)│  │ • 5v5 xGF%, CF%, FF%, HD Share  │ │
│  │ • Left-closed Rolling & EWMA     │  │ • Special Teams (PP%, PK% edge) │ │
│  │ • Rest Days, B2B, 3-in-4, Travel │  │ • PDO Luck / Regression Signal  │ │
│  │ • Season-Boundary Shrinkage      │  │ • Starting Goalie Rolling GSAx  │ │
│  └──────────────────────────────────┘  │ • TOI-Weighted Roster Strength  │ │
│                                        └─────────────────────────────────┘ │
└─────────────────────────────────────┬──────────────────────────────────────┘
                                      │
                                      ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ 3. TWO-STAGE PREDICTION PIPELINE                                           │
│                                                                            │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │ STAGE 1: MANDATORY GAME OUTCOME MODEL                                │  │
│  │ • Inputs: Differential & Raw Pre-Game Team, Elo, Goalie, Roster Feat │  │
│  │ • Estimators: Elo Baseline + LightGBM/XGBoost + Probability Calib    │  │
│  │ • Output: Calibrated P(Home Win), P(Away Win), Implied Pace/Env      │  │
│  └──────────────────────────────────┬───────────────────────────────────┘  │
│                                     │                                      │
│                                     ▼ (Optional: --include-players)        │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │ STAGE 2: OPTIONAL PLAYER MATCHUP STAT PROJECTION MODEL               │  │
│  │ • Inputs: Player Rolling Rates (per-60 & per-game) + Projected TOI   │  │
│  │           + Opponent Defensive xGA/60 &PK + Opponent Goalie GSAx     │  │
│  │           + Stage 1 Context (P(Win), Implied Team Scoring Pace)      │  │
│  │ • Estimators: Skater & Goalie Multi-Target Count/Rate Regressors     │  │
│  │ • Reconciliation: Coherent scaling with Stage 1 team environment     │  │
│  │ • Output: Skater (E[G], E[A], E[PTS], E[SOG], E[TOI], P(1+ PT/G))    │  │
│  │           Goalie (E[SA], E[SV], E[GA], E[SV%])                       │  │
│  └──────────────────────────────────────────────────────────────────────┘  │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Two-Stage Prediction Architecture

A core requirement of the system is a **Two-Stage Prediction Process** during inference and evaluation:

### Stage 1: Calibrated Game Win Probability (Mandatory)
Every matchup prediction runs Stage 1.
* **Primary Target**: Binary outcome $y_{\text{win}} \in \{0, 1\}$, where $1$ denotes a Home Team win (including Overtime and Shootout) and $0$ denotes an Away Team win.
* **Auxiliary Context Target (Internal to Stage 1)**: Expected regulation/total team scoring rate $(\hat{\lambda}_{\text{home}}, \hat{\lambda}_{\text{away}})$ to quantify the matchup's offensive environment for Stage 2 conditioning.
* **Model Ensemble & Calibration**:
  1. **Dynamic Elo Baseline**: Produces an analytical win probability $P_{\text{Elo}}(\text{Home Win})$ from pre-game team ratings, home-ice advantage, and rest differentials.
  2. **Gradient Boosted Decision Trees (LightGBM / XGBoost)**: Trained on the full pre-game feature vector (Elo, rolling 5v5 $xG\%$, Corsi/Fenwick, special teams, PDO, starting goalie GSAx, TOI-weighted active roster quality, and schedule fatigue).
  3. **Out-of-Fold Probability Calibration**: Sigmoid (Platt scaling) or Isotonic Regression fitted strictly on a held-out chronological validation fold so predicted probabilities reflect true empirical win frequencies.

### Stage 2: Player Matchup Stat Projections (Optional)
When the user requests player projections (e.g., `sports-ml predict --home BOS --away TOR --date 2026-10-25 --include-players` or `predictor.predict_matchup(..., include_players=True)`), the pipeline executes Stage 2 for all active roster skaters and starting goalies in the matchup.

* **Why Condition Stage 2 on Stage 1?**
  Individual player counting stats depend heavily on both **individual usage/skill** and the **macro game environment** (matchup pace, opponent defensive suppression, opponent starting goalie, and game script/win probability). Passing Stage 1's calibrated $P(\text{Home Win})$ and expected team scoring environment into Stage 2 ensures player projections are context-aware.
* **Stage 2 Sub-Models**:
  1. **Usage / TOI Projector**: Predicts each active skater's expected Time on Ice ($\widehat{\text{TOI}}_{\text{even}}$, $\widehat{\text{TOI}}_{\text{PP}}$) based on their rolling deployment and any missing/injured teammates on the active roster.
  2. **Skater Stat Models**:
     * Predicts expected rate/count targets using Poisson / Tweedie objective LightGBM regressors:
       * $\hat{\mu}_{\text{SOG}}$ (Expected Shots on Goal)
       * $\hat{\mu}_{\text{G}}$ (Expected Goals)
       * $\hat{\mu}_{\text{A}}$ (Expected Assists)
       * $\hat{\mu}_{\text{PTS}} = \hat{\mu}_{\text{G}} + \hat{\mu}_{\text{A}}$ (Expected Points)
     * Derives milestone probabilities via Poisson survival functions:
       * $P(\text{Goals} \ge 1) = 1 - \exp(-\hat{\mu}_{\text{G}})$
       * $P(\text{Points} \ge 1) = 1 - \exp(-\hat{\mu}_{\text{PTS}})$
  3. **Goalie Stat Model**:
     * Predicts $\hat{\mu}_{\text{SA}}$ (Expected Shots Against), $\hat{\mu}_{\text{GA}}$ (Expected Goals Against), $\hat{\mu}_{\text{SV}} = \hat{\mu}_{\text{SA}} - \hat{\mu}_{\text{GA}}$, and expected Save Percentage $\widehat{\text{SV\%}}$.
* **Hierarchical Coherence Reconciliation**:
  * To prevent the sum of individual skater goal projections from drifting wildly from the team's macro scoring expectation, Stage 2 applies an optional soft proportional scaling factor so $\sum_{i \in \text{Roster}} \hat{\mu}_{G, i}$ aligns with the team's expected regulation/OT goals.

---

## 4. Multi-Sport Plugin Contract (NHL, MLB, PGA Extensibility)

To ensure adding sports requires **zero rewrites** of `src/sports_ml/core/` (hockey, soccer, baseball and football are implemented; **Golf (PGA)** is the planned next sport), the core engine is designed around two competition topologies (`head_to_head` and `multi_entrant_field`) and generalized exposure-normalized temporal primitives:

### 4.1 How `core/` Generalizes Across Hockey, Baseball, and Golf

| Architectural Dimension | `core/` Abstraction | Hockey (`sports/hockey/`) | Baseball (`sports/baseball/`, MLB & NPB) | Golf (`sports/golf/` - Future) | Football (`sports/football/`, NFL) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Competition Topology** | `head_to_head` (2 sides) & `multi_entrant_field` ($N$ entrants in an `event_id`) | `head_to_head` (Home Team vs. Away Team) | `head_to_head` (Home Team vs. Away Team, incl. same-day doubleheaders) | Both `multi_entrant_field` (120–156 golfers in 4-round event) & `head_to_head` (tournament/round matchups) | `head_to_head`; one game per team per week (`event_seq = 1`), byes, playoff bracket `WC/DIV/CON/SB` |
| **Temporal Ordering Key** | `(start_time_utc, event_seq, event_id)` (never assumes 1 game/day) | Regular season / playoff game timestamp | Handles Game 1 (`event_seq=1`) vs. Game 2 (`event_seq=2`) of MLB doubleheaders | Handles Round 1–4 (`event_seq=1..4`) sequential cut & tee-time ordering | Same key; Thursday → Sunday → Monday ordering by kickoff instant |
| **Exposure Rate Basis** | `pregame_exposure_rate(num, denom, scale)` | Per 60 minutes of TOI (`scale=60.0`) | Per PA / BF (`scale=1.0`) for batters; per 9 IP (`scale=9.0`) for pitchers | Per 18-hole round (`scale=1.0` or `18.0`) for Strokes Gained categories | Per play / per dropback (`scale=1.0`) |
| **Key Specialist / Context Unit** | Pluggable `ContextModifier` & `StarterUnit` hooks | Starting Goalie GSAx + Arena coordinates | Starting Pitcher (FIP/xFIP/Stuff+) + Bullpen workload + Ballpark/Weather factors | Course-fit profile (driving distance/accuracy, grass type) + Field strength | Starting QB (`FootballQBEloHook`) + rest/venue/altitude (`FootballVenueEloHook`) |
| **Stage 1 Mandatory Output** | Calibrated event outcome probabilities | Binary $P(\text{Home Win})$ + implied team goals $(\hat{\lambda}_H, \hat{\lambda}_A)$ | Binary $P(\text{Home Win})$ + implied team runs $(\hat{\lambda}_H, \hat{\lambda}_A)$ | Group-normalized field probs $\sum_i P(\text{Win}_i)=1$, $P(\text{Top 5/10/20})$, $P(\text{Make Cut})$, or H2H $P(A \text{ beats } B)$ | Binary $P(\text{Home Win})$ (ties excluded from targets, 0.5 in Elo) + expected team scores |
| **Stage 2 Optional Output** | Conditioned participant stat projections | Skaters: $E[\text{G, A, PTS, SOG, TOI}]$; Goalies: $E[\text{SA, SV, GA}]$ | Batters: $E[\text{H, HR, TB, RBI, R, K}]$; Pitchers: $E[\text{IP, K, ER, Outs}]$ | Golfers: $E[\text{SG:OTT, SG:APP, SG:ATG, SG:PUTT, Birdies, GIR, Score}]$ | QB, RB, WR/TE stat projections + anytime-TD probabilities |

### 4.2 Core vs. Sport Plugin Responsibilities

| Component | `core/` Responsibility (Sport-Agnostic) | `sports/<sport>/` Responsibility (Sport Plugin) |
| :--- | :--- | :--- |
| **Schemas (`core/contracts.py`)** | Enforces canonical event keys `(sport, season, event_id, event_seq, start_time_utc)` and participant keys `(event_id, entity_id, participant_id)`. | Maps sport API IDs (NHL, MLB StatsAPI/Statcast, PGA/DataGolf) into canonical schemas. |
| **Ratings (`core/features/ratings.py`)** | Pairwise Elo/Glicko engine (with starter-adjustment hooks) AND multi-entrant Plackett-Luce / field-adjusted skill rating engine. | Configures sport parameters (e.g., NHL $K=6$ & OT dampening; MLB SP-adjusted Elo; PGA field-adjusted Strokes Gained skill). |
| **Rolling Engine (`core/features/temporal.py`)** | Strictly shifted (`shift(1)`) Polars window expressions over $N$ appearances or EWMA spans $\alpha$, generalized `pregame_exposure_rate`, and Bayesian shrinkage. | Defines sport-specific columns to roll ($xGF_{5v5}$ & GSAx in NHL; $xwOBA$ & $xFIP$ in MLB; $SG:Total$ splits in PGA). |
| **Schedule (`core/features/schedule.py`)** | Computes days rest, back-to-backs, doubleheader turnarounds, $k$-in-$m$ density, geodesic venue travel distance, timezone shifts, and weekly-cadence rest/bye flags (`compute_weekly_cadence_features`). | Supplies venue coordinates, timezones, and optional venue/park/course environment factors. |
| **Modeling & Eval** | Walk-forward splitter, GBDT trainers, binary (incl. small-sample Platt/temperature) & group-softmax probability calibrators, Log Loss / Brier / Ranking / Poisson deviance evaluators. | Registers Stage 1 (Event Outcome) and Stage 2 (Participant Stat) feature sets and target columns. |

#### Core package layout

`core/` never imports `sports` or `cli`. `core/__init__.py` re-exports nothing: import the real module (e.g. `from sports_ml.core.features.temporal import pregame_rolling_mean`). Tests mirror this layout under `tests/core/<subpackage>/`; `contracts.py`, `errors.py`, `formatting.py` and `reporting.py` stay at the `core/` root.

| Subpackage | Purpose | Import rule |
| :--- | :--- | :--- |
| `core/features/` | Leak-free feature primitives: `temporal`, `shrinkage`, `schedule`, `ratings`, `seasons`. | Never imports `core/watchlist/`. |
| `core/modeling/` | `calibration`, `validation`, `evaluation`, `registry`, `predictor` template. | Never imports `core/watchlist/`. |
| `core/market/` | Evaluation-only market math: `market`, `market_lines`, `odds`. | Evaluation only; market columns never feed model features. |
| `core/data/` | Data plumbing: `cache`, `http`, `frames`, `health`. | Only the `sports`/`cli` ban applies. |
| `core/watchlist/` | Watchlist store, `TeamResolver` registry, Silver adapters, `--today` classification. | Not imported by `core/features/` or `core/modeling/`. |

### 4.3 Plugin Registry

Every sport is reached through one `SportPlugin` (a `runtime_checkable` `Protocol` in `sports/plugin.py`). Its members are `slug`, `leagues`, `team_resolver`, `build_watchlist_adapter`, `normalize_league`, `ingest`, `refresh_ingest`, `sync_current_season`, `build_features`, `backtest`, `train`, `predict`, `render_predictions`, `score` and `check_sources`; `IngestRequest` / `PredictRequest` carry the parsed CLI options.

* **Registry (`sports/registry.py`)**: `get_plugin(sport)` resolves `--sport` (raising `UserInputError` for an unknown sport), `register_plugin(plugin)` adds or replaces a plugin, `available_sports()` lists registered slugs, and the built-ins named in `BUILTIN_SPORTS` (`hockey`, `soccer`, `baseball`, `football`) are imported lazily from `sports/<sport>/plugin.py` (`PLUGIN`) on first lookup. The registry lives in `sports/`, not `core/`, so the `core <- sports <- cli` direction holds.
* **CLI commands only parse options and dispatch**: each `cli/commands/*.py` module builds a request, calls `get_plugin(sport)` and delegates; there are no `if sport == ...` branches in `cli/`. Per-sport orchestration lives in `sports/<sport>/service.py` (with `ingestion_steps.py` where the steps are numerous), Rich rendering in `sports/<sport>/reporting.py`; plugins receive the injected `Console` and never import `sports_ml.cli`.
* **Adding a sport** = a new `sports/<sport>/` package (standard root: `plugin.py`, `adapter.py`, `service.py`, `watchlist.py`, `reporting.py`, `constants`) plus one entry in `BUILTIN_SPORTS`. No CLI edits are needed.
* **Proof**: `tests/cli/test_plugin_dispatch.py` registers a fake plugin and drives every command through the CLI with zero CLI changes.

### 4.4 Dependency & Size Boundary Rules

`tests/architecture/test_architecture_boundaries.py` (an AST import scan) enforces the dependency direction `core <- sports/<sport> <- cli`:

1. `core/` never imports `sports` or `cli`.
2. `core/features/` and `core/modeling/` never import `core/watchlist/`.
3. `core/` has exactly one level of subpackages: only `contracts.py`, `errors.py`, `formatting.py` and `reporting.py` at the root, and exactly `data`, `features`, `market`, `modeling`, `watchlist` below it.
4. `sports/` never imports `cli`.
5. One `sports/<a>` never imports `sports/<b>`; shared code belongs in `core/`. (Shared modules directly under `sports/`, such as `registry.py` and `watchlist.py`, are not plugins.)
6. Every sport has the standard root files `__init__.py`, `adapter.py`, `plugin.py`, `reporting.py`, `service.py`, `watchlist.py` and a `constants` module or package; the only other allowed root modules are `ingestion_steps.py`, `ids.py` and `innings.py`.
7. No `models/`, `features/` or `ingestion/` folder of a sport has more than 9 loose modules (group families into one-level subpackages).

`tests/architecture/test_code_size_limits.py` (an `ast` test with no allowlist) caps functions at **120 lines** and non-constant modules at **700 lines**; pure-data `constants` modules/packages are exempt from the module cap.

---

## 5. Repository Directory Structure

This is a representative map of the current repository, not a complete file inventory.
Work scope comes from GitHub issues (see
[CONTRIBUTING.md](../CONTRIBUTING.md#5-development-workflow-issue---pr)).

```text
sports-analytics-ml/
├── .github/
│   ├── agents/
│   │   ├── sports-ml-architect.agent.md
│   │   └── sports-ml-developer.agent.md
│   ├── ISSUE_TEMPLATE/
│   │   ├── feature.md               # Feature / enhancement issue template
│   │   └── bug.md                   # Bug report issue template
│   ├── pull_request_template.md     # PR template (leakage + verification checklist)
│   ├── skills/
│   │   ├── create-issue/
│   │   │   └── SKILL.md             # /create-issue draft & file feature/bug issues from templates
│   │   ├── implement-issue/
│   │   │   └── SKILL.md             # /implement-issue issue-driven implementation & verification
│   │   ├── create-pull-request/
│   │   │   └── SKILL.md             # /create-pull-request open a PR from the template
│   │   ├── review-pull-request/
│   │   │   └── SKILL.md             # /review-pull-request leakage/architecture/test review
│   │   ├── address-pr-comments/
│   │   │   └── SKILL.md             # /address-pr-comments resolve review feedback
│   │   ├── leak-free-feature-audit/
│   │   │   └── SKILL.md             # /leak-free-feature-audit rules & pytest template
│   │   ├── onboard-sport-plugin/
│   │   │   └── SKILL.md             # Playbook for adding MLB Baseball & PGA Golf plugins
│   │   └── update-documentation/
│   │       └── SKILL.md             # Review and synchronize directly affected documentation
│   └── workflows/
│       ├── ci.yml                   # Required sports-ml offline CI gate
│       ├── factory-ci.yml           # Separate non-required factory offline checks
│       ├── issue-code-automation.yml # Manual, opt-in: oldest approved issue → PR proof
│       └── data-sources-health.yml  # Daily scheduled canary for NHL API, MoneyPuck & DailyFaceoff
├── factory/
│   ├── docs/                        # Factory evaluation and operational findings
│   └── tests/                       # Offline tests for factory workflows
├── docs/
│   ├── architecture.md              # This system architecture blueprint
│   ├── hockey-data-and-features.md  # NHL schemas, data sources & feature specs
│   ├── soccer-data-and-features.md  # EPL schemas, data sources & feature specs
│   ├── baseball-data-and-features.md # MLB/NPB schemas, data sources & feature specs
│   ├── football-data-and-features.md # NFL schemas, data sources & feature specs
│   ├── operations.md                # CLI runbook: ingest, train, predict, backtest, score
│   ├── stage1-model-training.md     # Hockey Stage 1 training notes & feature importance
│   ├── stage2-model-training.md     # Hockey Stage 2 training notes & feature importance
├── data/                            # Git-ignored local data lakehouse (Parquet + Gzip raw cache)
│   ├── raw/                         # Gzip-compressed (.csv.gz, .json.gz) HTTP caches + .meta.json sidecars
│   ├── bronze/                      # Normalized typed Parquet tables
│   ├── silver/                      # Entity-aligned game, team_game, skater_game, goalie_game
│   ├── gold/                        # Pre-game feature matrices for Stage 1 & Stage 2
│   └── predictions/                 # Append-only live prediction ledger (Parquet audit log)
├── artifacts/                       # Git-ignored trained model bundles + metadata.json fingerprints
├── .gitignore                       # Blocks data/, artifacts/, .venv/, and caches from git
├── .python-version                  # Pins local uv/Python environment to 3.11 (matching CI)
├── AGENTS.md                        # Shared agent guidance and links to detailed repository rules
├── README.md                        # Quickstart guide, CLI examples & skill catalog
├── pyproject.toml                   # Dependencies, ruff, mypy, and pytest configuration
├── uv.lock                          # Reproducible transitive dependency lockfile
├── src/
│   └── sports_ml/
│       ├── __init__.py
│       ├── cli/                     # Typer CLI package (parses options, dispatches via the plugin registry)
│       │   ├── __init__.py          # Re-exports the root `sports-ml` app
│       │   ├── app.py               # Typer app assembly: command registration only
│       │   ├── context.py           # Shared Rich console + `UserInputError` -> usage-error mapping
│       │   ├── options.py           # Reusable Typer option/argument aliases (`predict` flags)
│       │   ├── commands/            # One thin module per command: ingest, features, train, refresh, backtest, predict, score, check_sources, cache (`compact-cache`), watchlist (`watchlist add|remove|list` + `predict --watchlist` runner)
│       │   └── render/
│       │       └── watchlist.py     # Watchlist run Rich rendering
│       ├── orchestration/
│       │   └── refresh.py           # `refresh` outcome contract: ingestion report, per-sport isolation + refresh lock, optional concurrent sports, summary types
│       ├── config.py                # Pydantic settings (paths, seasons, hyperparameters)
│       ├── core/                    # SPORT-AGNOSTIC ML ENGINE
│       │   ├── __init__.py          # Package marker only (no re-exports; import the real module)
│       │   ├── contracts.py         # SportAdapter protocol & Pydantic/Polars schema contracts
│       │   ├── errors.py            # Domain errors surfaced to users as CLI usage errors
│       │   ├── formatting.py        # Formatting helpers for prediction CLI output
│       │   ├── reporting.py         # Sport-agnostic Rich rendering shared by sport plugins
│       │   ├── features/            # Leak-free feature primitives
│       │   │   ├── temporal.py      # Anti-leakage guards, shift(1) rolling & EWMA Polars expressions
│       │   │   ├── shrinkage.py     # Early-season Bayesian prior / prior-season blending
│       │   │   ├── schedule.py      # Rest days, B2B, 3-in-4, arena haversine travel & timezone calculator
│       │   │   ├── ratings.py       # Dynamic Elo / Glicko rating engine
│       │   │   └── seasons.py       # Season and date selection parsing
│       │   ├── modeling/            # Modeling support
│       │   │   ├── calibration.py   # Out-of-fold Platt / Isotonic probability calibration
│       │   │   ├── validation.py    # Walk-forward expanding & sliding window time-series splitters
│       │   │   ├── evaluation.py    # Log Loss, Brier Score, ECE, ROI & player MAE/Poisson metrics
│       │   │   ├── registry.py      # Artifact serialization, metadata & model registry
│       │   │   ├── context.py       # Run-scoped PredictionContext: shared Gold/Silver inputs, rebuilt when input files change
│       │   │   ├── ledger.py        # Prediction-ledger appends; captured/replayed writes and ordered concurrent matchups (`run_matchups`)
│       │   │   └── predictor.py     # Shared two-stage matchup predictor template
│       │   ├── market/              # Evaluation-only market math (never feeds features)
│       │   │   ├── market.py        # Odds conversion, de-vigging, edge/ROI evaluation & market-column firewall
│       │   │   ├── market_lines.py  # Point-spread / total line-market evaluation (ATS, over/under, CLV)
│       │   │   └── odds.py          # The-Odds-API payload traversal helpers
│       │   ├── data/                # Data plumbing
│       │   │   ├── cache.py         # Transparent .csv.gz / .json.gz cache I/O, legacy fallback & in-place compaction
│       │   │   ├── http.py          # HTTP retry predicates and `Retry-After`-aware backoff for `tenacity` clients
│       │   │   ├── frames.py        # Polars/NumPy frame and UTC timestamp helpers
│       │   │   ├── locks.py         # Cross-process `file_lock` (flock) for shared writes
│       │   │   ├── tables.py        # Atomic Silver/Gold Parquet writes, per-table update lock, Gold write lock
│       │   │   ├── concurrency.py   # Opt-in `ConcurrencyLimits` validation, shared `ExecutionBudget`, ordered `map_ordered` / `prefetch` helpers (used by `ingest --max-concurrent-requests`)
│       │   │   └── health.py        # Upstream data source health check result type
│       │   └── watchlist/           # Cross-sport watchlist engine
│       │       ├── watchlist.py     # Watchlist store (TOML, atomic), TeamResolver registry, orchestrator
│       │       ├── watchlist_silver.py # Sport-agnostic watchlist adapter builders (Silver schedule/ledger readers, locator, upcoming-game preflight)
│       │       ├── watchlist_saved.py  # Latest verifiable pregame ledger row for started/finished games
│       │       ├── watchlist_status.py # `EventStatus` + `classify_event` (kickoff/state classification)
│       │       ├── watchlist_discovery.py # `--today`: skip a sport's full sync when live + cached schedules agree the slate is settled
│       │       └── watchlist_today.py  # `--today` slate classification, concurrent per-sport/per-game runs over the same adapters
│       └── sports/
│           ├── plugin.py            # `SportPlugin` protocol + `IngestRequest` / `PredictRequest`
│           ├── registry.py          # `get_plugin` / `register_plugin` / `available_sports`; `BUILTIN_SPORTS`
│           ├── watchlist.py         # Composes every registered plugin's team resolver / watchlist adapter
│           │
│           │   # Standard sport root (enforced by tests/architecture): plugin.py, adapter.py, service.py,
│           │   # watchlist.py, reporting.py, constants[.py | /]; optional ingestion_steps.py, ids.py, innings.py
│           ├── baseball/            # MLB & NPB BASEBALL PLUGIN
│           │   ├── plugin.py        # BaseballPlugin: the `SportPlugin` implementation (`PLUGIN`)
│           │   ├── adapter.py       # BaseballAdapter implementing SportAdapter
│           │   ├── service.py       # Per-sport ingest / features / train / backtest / predict / score orchestration
│           │   ├── ingestion_steps.py # Ingestion pipeline steps used by `service.py`
│           │   ├── watchlist.py     # Baseball team resolver + watchlist adapter
│           │   ├── reporting.py     # Rich renderers for predictions and reports
│           │   ├── innings.py       # `parse_baseball_ip_to_outs` / `outs_to_true_innings`
│           │   ├── constants/       # Data-only package: aliases, lookup, metadata, priors, schemas, teams, venues
│           │   ├── ingestion/       # `mlb/` (api, boxscore, schedule), `npb/` (client, schedule, boxscore, micro), statcast, statcast_micro, lineups, odds, reconciler, game_outcome, health
│           │   ├── features/        # team, pitcher, bullpen, lineup, player, translation (cross-league), elo_hooks, pipeline
│           │   └── models/          # gold_features, matchup_row, ledger_scoring, prediction_types, negative_binomial; `predictor/` (predictor, assembly, players), `stage1/` (game, fit, backtest, targets), `stage2/` (player, reconcile)
│           ├── football/            # NFL FOOTBALL PLUGIN
│           │   ├── plugin.py        # FootballPlugin: the `SportPlugin` implementation (`PLUGIN`)
│           │   ├── adapter.py       # FootballAdapter implementing SportAdapter
│           │   ├── service.py       # Per-sport orchestration (incl. the ingestion steps)
│           │   ├── watchlist.py     # Football team resolver + watchlist adapter
│           │   ├── reporting.py     # Rich renderers for predictions and reports
│           │   ├── ids.py           # `gsis_id_to_int` and related ID helpers
│           │   ├── constants/       # Data-only package: teams, stadiums, game_ids, ratings, micro, stage2_priors, schemas, metadata
│           │   ├── ingestion/       # nflverse_client, lineups (2-tier QB resolver), health, ingestor, weather (Open-Meteo forecasts), pbp_aggregates, pbp_micro + ngs (micro logs), odds (closing-line archive/live snapshot); `reconciler/` (reconciler, games, logs, availability)
│           │   ├── models/
│           │   │   ├── stage1/          # `game.py` (calibrated win prob + expected scores, walk-forward backtest), `model.py`
│           │   │   ├── stage2_player.py # QB/RB/WR/TE projections, opportunity-conserving reconciliation
│           │   │   ├── market_eval.py   # Evaluation-only closing-odds benchmark, ATS/total/CLV
│           │   │   ├── predictor/       # FootballMatchupPredictor (`predictor.py`), `ledger`, `qb` warnings, `silver`, `stage2`, `types`
│           │   │   └── training.py      # Fingerprinted artifacts/football bundle persistence
│           │   └── features/
│           │       ├── elo_hooks.py        # MOV Elo driver, starting-QB & venue Elo hooks
│           │       ├── schedule_hooks.py   # Weekly cadence, Thursday/Monday, body-clock & international travel
│           │       ├── team/               # Rolling/EWMA EPA, ridge SoS, luck signals, cold-start shrinkage (`team.py`, `config.py`)
│           │       ├── qb.py               # Starting-QB features, draft priors, qb_value for the Elo hook
│           │       ├── schedule_context.py # Per-game rest/travel/round context + Elo & QB-adjusted Elo
│           │       ├── micro.py            # Rolling PROE/pace/pressure-proxy/CPOE/red-zone micro features
│           │       ├── environment.py      # Wind/cold/precip penalties, roof/surface/altitude interactions, env shifts
│           │       ├── availability.py     # Position-group availability indices, empirical start probabilities
│           │       ├── player/             # Stage 2 player Gold rows (`player.py`, `row`, `state`, `columns`)
│           │       └── pipeline.py         # Gold stage1/stage2 parquet + odds/observed-outcome firewall
│           ├── hockey/              # NHL HOCKEY PLUGIN
│           │   ├── __init__.py
│           │   ├── plugin.py        # HockeyPlugin: the `SportPlugin` implementation (`PLUGIN`)
│           │   ├── adapter.py       # HockeyAdapter implementing SportAdapter
│           │   ├── service.py       # Per-sport ingest / features / train / backtest / predict / score orchestration
│           │   ├── ingestion_steps.py # Ingestion pipeline steps used by `service.py`
│           │   ├── watchlist.py     # Hockey team resolver + watchlist adapter
│           │   ├── reporting.py     # Rich renderers for predictions and reports
│           │   ├── constants.py     # NHL 32 teams, arena coordinates, ID mappings
│           │   ├── ingestion/
│           │   │   ├── nhl_api.py   # Async/cached client for api-web.nhle.com (schedule, boxscore, roster)
│           │   │   ├── nhl_boxscore.py # Boxscore payload parser
│           │   │   ├── moneypuck.py # Downloader & parser for MoneyPuck teams/skaters/goalies CSVs
│           │   │   ├── pbp_shots.py # Play-by-play shot events -> micro logs
│           │   │   ├── shifts.py    # Shift charts -> overlap / QoC / QoT
│           │   │   ├── odds.py      # Evaluation-only closing-odds ingestion
│           │   │   ├── lineups.py   # 2-Tier live pre-game lineup, starting goalie & injury resolver
│           │   │   ├── health.py    # Upstream connectivity & schema contract probes (`check-sources`)
│           │   │   └── reconciler.py# Joins NHL API & MoneyPuck into Bronze/Silver Parquet tables
│           │   ├── features/
│           │   │   ├── team/        # 5v5 xG%, Corsi, Fenwick, PDO, Special Teams rolling features (`team.py`, `rolling`, `priors`)
│           │   │   ├── goalie.py    # Starting goalie resolver & rolling GSAx / SV% features
│           │   │   ├── roster.py    # TOI-weighted active skater aggregation for Stage 1 game features
│           │   │   ├── player.py    # Individual skater & goalie matchup feature builder for Stage 2
│           │   │   └── pipeline.py  # Gold stage1/stage2 parquet + odds firewall
│           │   └── models/
│           │       ├── stage1_game.py   # Mandatory Calibrated Win Probability model pipeline
│           │       ├── stage2_player.py # Optional Skater/Goalie stat projection pipeline & reconciler
│           │       ├── prediction_types.py # Prediction result dataclasses
│           │       └── predictor/       # Unified two-stage matchup inference service (`predictor.py`, `inputs`, `players`, `roster`)
│           └── soccer/              # EPL SOCCER PLUGIN
│               ├── plugin.py        # SoccerPlugin: the `SportPlugin` implementation (`PLUGIN`)
│               ├── adapter.py       # SoccerAdapter implementing SportAdapter
│               ├── service.py       # Per-sport orchestration (ingest / features / train / predict)
│               ├── ingestion_steps.py # Ingest state and live-feed fetching (overlapping providers, concurrent FPL summaries)
│               ├── watchlist.py     # Soccer team resolver + watchlist adapter
│               ├── reporting.py     # Rich renderers for predictions and reports
│               ├── constants.py     # EPL teams, aliases, Silver schemas
│               ├── ingestion/       # football_data, fpl_api, understat, shot_events, non_league_fixtures, lineups, odds, health; `reconciler/` (reconciler, team_logs)
│               ├── features/        # `team/` (team, rolling, priors, fatigue), goalkeeper, roster, player, pipeline
│               └── models/          # gold_features, matchup_row, ledger_scoring, player_projections, stage2_player; `predictor/` (predictor, inputs), `stage1/` (match, columns)
└── tests/
    ├── conftest.py                  # Synthetic multi-season NHL fixtures (deterministic Polars DataFrames)
    ├── architecture/                # `test_architecture_boundaries.py` (import/layout rules), `test_code_size_limits.py` (<= 120-line functions, <= 700-line modules)
    ├── cli/                         # `test_plugin_dispatch.py` (fake plugin through every command), `test_watchlist_cli_e2e.py`
    ├── core/                        # Mirrors src/sports_ml/core/ subpackages
    │   ├── features/
    │   │   ├── test_temporal_leakage.py # Property tests proving future mutations never alter past features
    │   │   ├── test_ratings.py      # Elo update, HFA, OT handling & offseason regression tests
    │   │   └── test_schedule.py     # B2B, rest, travel distance & boundary tests
    │   ├── modeling/                # test_validation, test_predictor, test_context, test_ledger (captured ledger writes, ordered concurrent matchups), test_registry_publish (pickle integrity, atomic publish), test_multiclass_calibration_eval
    │   ├── market/                  # test_market
    │   ├── data/                    # test_cache_compaction, test_tables (atomic/locked Silver & Gold writes), test_concurrency (limits + execution budget)
    │   ├── watchlist/               # test_watchlist
    │   ├── test_formatting.py
    │   └── test_shared_helpers.py
    ├── fixtures/                    # Shared test data; `providers.py` is a thread-safe fake HTTP provider (latency, rendezvous overlap proof, failure injection)
    ├── golden/                      # Golden-digest regression tests for the Phase 5 function splits (+ `digest.py` helper)
    ├── orchestration/               # test_refresh
    └── sports/
        ├── baseball/ football/ hockey/ soccer/   # one folder per sport, same shape:
        │   ├── models/              # test_stage1_model, test_stage2_player
        │   ├── features/            # Sport feature tests (rolling, Elo, schedule, micro, ...)
        │   ├── ingestion/           # Parser, schema normalization & ID reconciliation tests; hockey/soccer `test_parallel_ingestion.py` (sequential-vs-concurrent equivalence, in-flight caps, retries)
        │   └── test_*_cli_e2e.py, test_*odds_firewall.py, adapter/constants tests at the sport root
        └── football/synthetic*.py   # Shared synthetic NFL fixtures
```

---

## 6. CLI & Python API Ergonomics

### Python API compatibility

The dead-code cleanup removes the following previously importable or publicly accessible
helpers. Callers outside this repository must update before upgrading; an absence of internal
references does not establish that external callers do not use them.

* Core: `compute_regressed_prior`, `decimal_to_american`, `MarketEdgeReport.get_slice`,
  `LineBettingReport.get_bucket`, `PredictionContext.invalidate`, the
  `BenchmarkComparisonReport.beats_home_baseline_*` and
  `MulticlassBenchmarkReport.beats_empirical_prior_*` properties, `SavedPick.verified`,
  `WatchedGame.labels`, and `ExecutionBudget.sequential`.
* Baseball: `NPBClient.fetch_active_rosters`, `ResolvedBaseballTeamLineup.active_batter_ids`, and
  `StatcastClient.fetch_season_pitcher_metrics` / `fetch_season_batter_metrics`.
* Hockey: `NHLWebAPIClient.fetch_game_landing`.
* Soccer: `UnderstatClient.fetch_season_player_matches`.
* Football: `FootballOddsIngestor.apply_to_games` and `OpenMeteoForecastClient.load_cached`.

### Command-Line Interface (`sports-ml`)
Built with `typer` and `rich`. The CLI is designed around two workflows: a **streamlined daily workflow** (where intermediate steps run automatically under the hood) and **granular developer commands** for data backfills, feature experimentation, and walk-forward accuracy testing.

#### A. Streamlined Daily & Setup Workflow
You do **not** need to manually run `features build` or `backtest` just to train a model or predict tonight's games:
* `sports-ml train` automatically builds/updates the Gold feature tables from your Silver data if they are missing or stale before fitting the model.
* `sports-ml predict` **connects live by default** (use `--offline` only if you want to skip network calls): it incrementally syncs completed current-season games through yesterday, pulls tonight's live matchup context via the **2-Tier Live Lineup & Goalie Resolver** (Tier 1: NHL API official pre-game warmup lineup & active roster; Tier 2: daytime morning-skate starting goalies, line combinations, and injury statuses), refreshes pre-game rolling features, and outputs predictions in one command. `--max-concurrent-matchups N` (1-4, default 4 capped at the CPU count; `1` forces sequential) predicts matchups concurrently, and with `--watchlist` `--max-concurrent-sports N` (1-4, default 4 capped at the CPU count) syncs and predicts sports at the same time, both with identical output and ledger rows (football's matchups always run sequentially).

```bash
# First-Time Setup (or periodic monthly retrain):
# 1. Backfill historical seasons + current season to date
sports-ml ingest --sport hockey --seasons 20222023,20232024,20242025,20252026 --current-season

# 2. Auto-build features & fit Stage 1 (Win Prob) + Stage 2 (Player Stats) models
sports-ml train --sport hockey --include-stage2

# ------------------------------------------------------------------------------
# Day-to-Day Usage (1 Command — connects live by default for stats, injuries & starters):
# Sync current season to date, pull live rosters/goalies/injuries, and predict tonight's slate
sports-ml predict --sport hockey --date 2026-10-25

# Predict a specific matchup with Stage 2 Optional Player Stat Projections enabled
sports-ml predict --sport hockey --date 2026-10-25 --matchup TOR@BOS --include-players
```

#### B. Granular Model Development & Evaluation Commands
Used when experimenting with new features, auditing data, or measuring out-of-sample model accuracy without re-running the entire pipeline:

| Command | Purpose | Required for Daily Predictions? |
| :--- | :--- | :--- |
| `sports-ml ingest` | Downloads/caches raw NHL API & MoneyPuck data into Silver Parquet tables. `--max-concurrent-requests N` (1-4, default 1) opts in to bounded concurrent provider requests with identical output. | Automatic during `predict` |
| `sports-ml features build` | Recomputes pre-game rolling windows, Elo, goalie GSAx, and roster weights into Gold Parquet tables without hitting the network. | Automatic during `train` and `predict` |
| `sports-ml backtest` | **"Time Machine" Evaluator**: Simulates training and predicting across historical seasons month-by-month to score Log Loss, Brier Score, and calibration against baselines. | **No** (Evaluation / R&D only) |
| `sports-ml train` | Fits the production LightGBM + Calibrator bundle on all completed games and saves to `artifacts/` with a `metadata.json` schema fingerprint. | Run once initially, then periodically (e.g., weekly/monthly) |
| `sports-ml refresh` | One-shot upkeep for all sports (or `--sport X`): catches up the active season (hockey: every completed game missing a boxscore; soccer/baseball/football: season-level feeds per source), rebuilds Gold features, and retrains Stage 1 + Stage 2 on all completed history. Required-source failures skip that sport's retraining, the prior `latest` bundle is replaced only after the new one is fully staged and validated, and the exit code is non-zero if any sport failed. Never guesses a backfill start year. | Run periodically (e.g., daily/weekly) after an initial `ingest --from-year` backfill |
| `sports-ml score-predictions` | Joins the append-only live prediction ledger (`data/predictions/`) against completed game/player boxscores to score real-world pre-game predictions. | **No** (Live season audit only) |
| `sports-ml check-sources` | Verifies live HTTP reachability and Polars/JSON schema contracts across Official NHL Web API, MoneyPuck CSVs, and DailyFaceoff `__NEXT_DATA__`. | **No** (Daily scheduled canary / diagnostics) |
| `sports-ml compact-cache` | Compacts existing uncompressed `data/raw/` `.csv` / `.json` caches into `.csv.gz` / `.json.gz` and deduplicates cumulative `teams_YYYY.csv` files in place without network calls. | **No** (One-time migration / storage maintenance) |

```bash
# Verify live connectivity and schema contracts across all external feeds
sports-ml check-sources --sport hockey

# NFL Football (Milestones 23-26)
sports-ml check-sources --sport football --league nfl
sports-ml ingest --sport football --league nfl --from-year 2018
sports-ml features build --sport football --league nfl
sports-ml train --sport football --include-stage2
sports-ml backtest --sport football --stage all --splits 2
sports-ml predict --sport football --season 2026 --week 9 --matchup KC@BUF --include-players
sports-ml score-predictions --sport football

# Watchlist (Milestone 30): a thin orchestration layer over each plugin's predict_team_next_games
sports-ml watchlist add --sport hockey --team COL
sports-ml watchlist list
sports-ml predict --watchlist --games 1 --offline

# Sync only the current season to date (or a specific date window)
sports-ml ingest --sport hockey --current-season
sports-ml ingest --sport hockey --start-date 2026-10-17 --end-date 2026-10-25

# Rebuild Gold feature tables locally after tweaking feature parameters (zero network calls)
sports-ml features build --sport hockey

# Run walk-forward time-series backtesting to evaluate model accuracy (R&D / validation only)
sports-ml backtest --sport hockey --stage 1
sports-ml backtest --sport hockey --stage all
```

### Watchlist Boundary
The watchlist is one feature split across three layers, each with a single responsibility:

| Layer | Location | Owns |
| :--- | :--- | :--- |
| Agnostic engine | `core/watchlist/watchlist.py`, `core/watchlist/watchlist_today.py`, `core/watchlist/watchlist_discovery.py`, `core/watchlist/watchlist_silver.py` | Config store, `TeamResolver` registry, next-N and `--today` orchestration (including the sync-skip decision from each adapter's optional `discover_slate` live schedule read), Silver schedule/ledger readers and the generic adapter builder. Never imports a sport. |
| Sport hooks | `sports/<sport>/watchlist.py` | The sport's `TeamResolver` and `build_watchlist_adapter(...)` over its predictor (`predict_team_next_games`, `predict_matchup`). Exposed to the CLI only through `SportPlugin.team_resolver` / `SportPlugin.build_watchlist_adapter`. |
| Composition and UI | `sports/watchlist.py`, `cli/commands/watchlist.py`, `cli/render/watchlist.py` | `sports/watchlist.py` composes every registered plugin's resolver/adapter; the CLI parses options, runs them, and renders. Live sync and per-sport rendering go through `SportPlugin.sync_current_season` / `render_predictions`. |

A new sport therefore adds watchlist support by implementing two plugin members, with no CLI edits.

### Python Package API
```python
from datetime import date
from sports_ml.sports.hockey.models.predictor import HockeyMatchupPredictor

predictor = HockeyMatchupPredictor.from_artifacts("artifacts/hockey/latest")

# Stage 1 only (Mandatory Calibrated Win Probability)
game_pred = predictor.predict_matchup(
    home_team="BOS",
    away_team="TOR",
    game_date=date(2026, 10, 25),
    include_players=False,
)
# -> game_pred.home_win_prob == 0.564, game_pred.away_win_prob == 0.436, game_pred.player_projections == None

# Stage 1 + Stage 2 (With Player Stat Projections for both teams)
full_pred = predictor.predict_matchup(
    home_team="BOS",
    away_team="TOR",
    game_date=date(2026, 10, 25),
    include_players=True,
)
# -> full_pred.home_win_prob == 0.564
# -> full_pred.player_projections.home_skaters (Polars DataFrame of E[G], E[A], E[PTS], E[SOG], E[TOI], P(1+ PT))
# -> full_pred.player_projections.away_skaters
# -> full_pred.player_projections.goalies
```

---

## 7. Technology Stack Summary

| Layer | Package | Rationale |
| :--- | :--- | :--- |
| **Language** | Python 3.11+ | Modern typing (`Self`, `Protocol`, union types) and performance. |
| **DataFrame & Storage** | `polars` + `pyarrow` | Expressive lazy window functions, zero-copy Parquet I/O, strict schema enforcement, no index-alignment bugs. |
| **Data Contracts** | `pydantic >= 2.0` | Validated configuration, API payload parsing, and prediction output schemas. |
| **HTTP & Ingestion** | `httpx` + `tenacity` | Async/sync HTTP client with deterministic disk caching and exponential backoff retries. |
| **ML & Calibration** | `lightgbm`, `scikit-learn`, `scipy` | State-of-the-art GBDTs for tabular classification/Poisson count regression, plus isotonic/Platt calibration. |
| **CLI & Formatting** | `typer`, `rich` | Clean CLI subcommands and readable matchup/player projection tables. |
| **Linting, Typing & Testing** | `ruff`, `mypy`, `pytest`, `pytest-cov` | Fast linting/formatting, strict static type checking, and offline unit/anti-leakage test coverage. |

---

## 8. Coding Standards, Unit Testing Strategy & GitHub CI

### 8.1 Coding Standards, Linting & Type Checking
All code quality rules are configured centrally in `pyproject.toml` and enforced locally and in CI:
1. **`ruff` (Linting + Formatting)**:
   * The sports-ml gate checks the repository excluding `factory/`; Factory CI checks
     `factory/` separately. Gate commands are in [CONTRIBUTING.md](../CONTRIBUTING.md#quality-gate).
   * Enabled rule sets: `E` / `F` (pycodestyle & Pyflakes), `I` (import sorting), `B` (flake8-bugbear), `UP` (pyupgrade for Python 3.11+ syntax), `SIM` (code simplification), and `NPY` (NumPy/array best practices).
2. **`mypy` (Static Type Checking)**:
   * Enforces explicit type annotations on all public functions, methods, and `SportAdapter` protocol implementations across `src/sports_ml/` and `tests/`.
3. **Polars + Pydantic Data Schema Validation**:
   * Silver and Gold Parquet tables are validated against canonical Polars column/dtype contracts (`Int64`, `Float64`, `Datetime("us", "UTC")`) and non-null constraints to prevent silent `NaN` propagation.

### 8.2 Offline Unit Testing Strategy (`pytest`)
All unit tests in `tests/` run **100% offline** in seconds using deterministic synthetic Polars DataFrames and saved JSON/CSV fixtures (never querying live external APIs during tests). Testing is focused on four high-leverage pillars:

1. **"Time Machine" Anti-Leakage Invariance Tests (`test_temporal_leakage.py`, `test_hockey_features.py`)**:
   * Generates features for a synthetic multi-game timeline, records the feature vector at event $t$, then mutates scores/stats for all events $\ge t$ and asserts that the feature vector at event $t$ remains **bit-for-bit identical**.
2. **Mathematical & Probability Invariants (`test_ratings.py`, `test_stage1_model.py`, `test_stage2_player.py`)**:
   * Pairwise Elo updates are strictly zero-sum ($\Delta E_{\text{home}} + \Delta E_{\text{away}} = 0$), and off-season regression moves ratings toward `1500`.
   * Stage 1 calibrated probabilities satisfy $0 < P < 1$ and $\sum P = 1.0$.
   * Stage 2 player projections (TOI, goals, assists, shots) are strictly non-negative ($\ge 0$) and respond monotonically to Stage 1 team scoring environment shifts.
3. **Temporal & Cold-Start Edge Cases (`test_schedule.py`, `test_hockey_features.py`)**:
   * Opening Night games and rookie/goalie debuts with `0` prior appearances resolve cleanly to shrunk priors with zero `NaN`s.
   * Schedule calculations handle month/year boundaries (e.g., Dec 31 $\rightarrow$ Jan 1), overtime/shootouts, and same-day doubleheaders (`event_seq = 1` vs. `2`).
4. **Ingestion Parser & Fallback Tests (`test_ingestion.py`)**:
   * Validates NHL API JSON and MoneyPuck CSV reconciliation, historical team tricode normalization (`ARI` $\rightarrow$ `UTA`, `S.J` $\rightarrow$ `SJS`), and graceful fallback when MoneyPuck data lags behind NHL API boxscores.

### 8.3 GitHub Actions Continuous Integration
1. **PR & Push Quality Gate (`.github/workflows/ci.yml`)**:
   The workflow runs on every `push` and `pull_request` to `main`. It always checks tracked-file hygiene, then runs the sports-ML quality gate only when changed paths can affect application code or that gate. Documentation-only and Factory-only changes skip dependency setup and the application checks; mixed changes run the gate. If Git cannot determine the changed paths, it runs the full gate. The existing required job name remains unchanged:
   * **Permissions**: `contents: read` (least privilege).
   * **Environment**: Ubuntu runner, Python 3.11+ with `uv` / lockfile (`uv.lock`) dependency caching.
   * **Always-run Hygiene Check**: Fails if any files under `data/`, `artifacts/`, or binary `.parquet`/`.pkl`/`.joblib` files are tracked in git.
   * **Conditional Verification Steps (100% offline)**:
     1. `ruff check . --extend-exclude factory` (linting)
     2. `ruff format --check . --extend-exclude factory` (formatting check)
     3. `mypy src tests` (static type checking)
     4. `pytest --cov=sports_ml --cov-fail-under=<floor>` (unit, schema, anti-leakage, golden and architecture test suite; the coverage floor is ratcheted in `ci.yml`)
   * **Selection**: Application and test paths, CI/dependency configuration, and hygiene-sensitive paths run the gate. Path selection is tested offline in `tests/architecture/test_ci_path_selection.py`; renames and deletions are considered, and unavailable diffs fail safe to the full gate.
2. **Factory Offline Checks (`.github/workflows/factory-ci.yml`)**:
   Runs separately on PRs and pushes to `main`, linting and type-checking `factory/`
   and running its offline tests. It does not call Gemini or require factory credentials.
   It is not a required PR check; the sports-ml gate excludes factory tests and linting.
   The separate manual `.github/workflows/issue-code-automation.yml` implements the
   issue named by its optional `issue_number` input, or the oldest eligible open
   `factory-approved` issue when blank; either way the issue must be eligible (maintainer author, no existing
   factory branch or PR, and a `## Factory targets` list of Python files under `src/` or `tests/`
   and/or workflow files, with an optional read-only `## Factory context` list) and exits successfully without a provider request when none exists. It must
   remain disabled until maintainers confirm the spending controls documented in
   [`factory/README.md`](../factory/README.md). A code proposal and then a documentation proposal are each requested using
   either the model chosen in the workflow's `model` dropdown (no fallback) or, for `auto`, up to three models in order, falling back only on HTTP 503 without a reported quota or authorization
   error; the prompt contains the issue, the existing target files, and repository guidance
   from the base revision (`CONTRIBUTING.md` sections 1 and 3, `implement-issue` steps 4 to 6,
   and the leak-free audit skill for feature-like targets). The documentation pass sees the
   code diff and a fixed set of candidate docs (`README.md`, `docs/operations.md`,
   `docs/architecture.md`, the relevant sport spec) and returns exact text edits; if it fails,
   the PR is still opened and says documentation was not updated. The proposal is
   structurally validated and bound to its base and the issue digest, then receives safe
   Ruff lint fixes and formatting if every file parses. A privileged job re-verifies the
   issue and artifact and opens a ready-for-review PR without executing code. Factory PRs then run
   the same required CI job as any other PR, directly on the runner; the factory does not
   run tests, request auto-merge, or automatically remediate failures. It is an
   experiment, not a validated production agent.
3. **Daily Upstream Connectivity Canary (`.github/workflows/data-sources-health.yml`)**:
   Runs daily at `14:00 UTC` (and on manual `workflow_dispatch`) to execute `uv run sports-ml check-sources` for hockey and soccer, verifying live reachability and schema contracts without coupling PR checks to third-party uptime. Both sports are checked even if one fails; the workflow still fails for any unhealthy source. Upstream outages or access restrictions (such as an Understat maintenance page or a DailyFaceoff HTTP 403) require the provider to restore access.

---

## 9. Operational Guardrails, Reproducibility & Auditability

### 9.1 Model Artifact Fingerprinting (`metadata.json` Checksums)
To prevent silent feature-schema drift between training and daily inference, `core/modeling/registry.py` writes a `metadata.json` alongside every saved model bundle (`artifacts/<sport>/<version>/metadata.json`) containing:
* Exact ordered list of Stage 1 and Stage 2 feature column names, Polars dtypes, and a SHA-256 schema fingerprint.
* Training data coverage (`min_event_date`, `max_event_date`, total events) and git commit SHA.
* Walk-forward validation metrics (`log_loss`, `brier_score`, `ece`) recorded at training time.
* Before `predict` executes, `core/modeling/registry.py` validates that the live input DataFrame matches the saved schema fingerprint and raises an actionable error if retraining is required.

### 9.2 Append-Only Live Prediction Ledger (`data/predictions/`)
Every invocation of `sports-ml predict` automatically appends the generated pre-game predictions (`predicted_at_utc`, `event_id`, `model_version`, `home_win_prob`, `away_win_prob`, confidence flags, and optional Stage 2 player projections) to `data/predictions/<sport>_predictions.parquet`.
* Running `sports-ml score-predictions --sport hockey` joins this ledger against subsequently completed `FINAL` games in `data/silver/` to evaluate real-world, live pre-game accuracy over the course of a season.

### 9.3 Pre-Prediction Data Confidence & Lineup Warnings
Live pre-game predictions surface explicit confidence indicators in the `Predictor` return object and print available warnings separately from the compact Rich CLI table. The default prediction table contains `Date`, `Matchup`, `Prediction`, `P(Away)`, and `P(Home)`; sports/leagues that can draw also include `P(Draw)`, and `Draw` can appear in the `Prediction` column. `predict --verbose` adds sport-specific context columns, and `predict --show-warnings` opts into prediction and watchlist-run warning output.
* **Starting Goalie Status**: Distinguishes `CONFIRMED` (official pre-game starter) from `PROJECTED` (inferred via primary non-B2B starter heuristic).
* **Data Freshness**: Displays the latest completed game date present in `data/silver/` and whether MoneyPuck $xG$ data is current or using the NHL API boxscore fallback.
* **Prior Shrinkage Flags**: Flags debuting rookies or early-season teams where Bayesian prior shrinkage accounts for $>50\%$ of the feature weight.

### 9.4 Deterministic Reproducibility & Git Hygiene
* **Lockfile (`uv.lock`)**: Guarantees identical package versions across local development and GitHub Actions CI.
* **Central Seed (`RANDOM_SEED = 42` in `config.py`)**: Propagated to all GBDT estimators, cross-validation splitters, and calibrators for deterministic training.
* **Strict `.gitignore`**: Excludes `data/`, `artifacts/`, `.venv/`, and tool caches so raw data and model binaries are never committed to the repository.

### 9.5 Artifact trust model
* **Model bundles are pickles.** They are local and git-ignored (`artifacts/`). Unpickling executes code, so only load bundles you trained yourself; never load bundles from untrusted sources.
* **Pickle hashes.** `ModelRegistry.save_bundle` records the SHA-256 of each pickle (`stage1_model_sha256`, `stage2_model_sha256`) in `metadata.json`. `ModelRegistry.load_bundle` verifies them **before** unpickling: a mismatch, a missing hash, or a stage-2 pickle added to or removed from the bundle after publication raises `ArtifactIntegrityError`. Bundles saved before the hashes existed are refused; retrain them.
* **Schema fingerprint.** The feature-schema SHA-256 fingerprint (`schema_sha256`, plus `stage2_schema_sha256` for Stage 2) is checked at inference time by `ModelRegistry.validate_features`.
* **Git SHA is audit-only.** `git_commit_sha` is recorded for traceability and is not enforced.
* **What the hashes do not cover.** They protect against corruption, partial writes, and swapping a pickle alone, **not** against someone who can rewrite both the pickle and `metadata.json`.
* **Atomic publication.** A bundle is written to a staging directory, loaded back and validated, and only then swapped into place, so a failed publish never leaves a half-written bundle (the previous bundle is restored on failure).
* **Process-shared writes.** Raw Gzip and NFL Parquet/weather caches and prediction-ledger updates use per-target POSIX file locks with a 30-second timeout; model bundle publication is serialized per sport. Lock files are retained under the user's system temporary directory so processes cannot bypass a lock by racing to recreate an unlinked lock file. This is local-host coordination, not distributed locking; lock timeout errors are surfaced to the caller.


