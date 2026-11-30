---
name: ingest-data
description: "Use when: running data ingestion (`sports-ml ingest`), verifying upstream feed connectivity (`sports-ml check-sources`), backfilling historical NHL, EPL or NFL seasons from a starting year (`--from-year`), syncing the active season to date (`--current-season`), fetching a specific date window (`--start-date` / `--end-date`), or reconciling raw caches into Silver Parquet tables for `--sport hockey` or `--sport soccer`."
argument-hint: "Specify --sport (hockey|soccer), --from-year (e.g., 2023), --current-season, --seasons (e.g., 20232024,20242025 or 2023-2026), or check-sources..."
user-invocable: true
disable-model-invocation: false
---

# Ingest Data Workflow (`/ingest-data`)

## When to Use
- When the user invokes `/ingest-data` or asks to pull, backfill, refresh, or reconcile NHL or EPL schedules, boxscores, rosters, and advanced stats into `data/silver/<sport>/`.
- When verifying live connectivity and schema contracts across external feeds (`sports-ml check-sources`).
- Before initial model training or when backfilling historical seasons from a starting year through the active season.

---

## Step-by-Step Execution Procedure

### Step 1: Select Ingestion Scope
Choose the appropriate ingestion mode based on the user's request:
1. **Upstream Connectivity & Schema Check (`sports-ml check-sources`)**:
   - Probes live HTTP reachability and Polars/JSON schema contracts across the Official NHL Web API (`/v1/schedule/now`, `/v1/roster/{TEAM}/current`), MoneyPuck CSVs, and DailyFaceoff `__NEXT_DATA__` (or FPL/Understat/Football-Data for `--sport soccer`).
2. **All Seasons From Year to Current (`--from-year YYYY` or `--since YYYY`)**:
   - Expands all seasons from the given start year (e.g., `--from-year 2023` or `--from-year 20232024`) through the active season, downloads/caches all historical seasons, and automatically includes the `--current-season` incremental sync.
3. **Current Season Incremental Sync (`--current-season`)**:
   - Pulls recent schedules and newly completed `FINAL` boxscores for the active season, refreshes current-season advanced stat feeds, and upserts into Silver Parquet tables.
4. **Date Range Sync (`--start-date YYYY-MM-DD --end-date YYYY-MM-DD`)**:
   - Fetches all NHL schedule weeks and completed boxscores within `[start_date, end_date]` and upserts them into `data/silver/hockey/`.
5. **Explicit Season List or Range (`--seasons 20232024,20242025` or `--seasons 2023-2026` / `2023+`)**:
   - Downloads/caches the specified seasons or season range and reconciles them into Silver tables.
6. **Offline Cache Reconciliation (`--offline`)**:
   - Re-parses and reconciles existing raw JSON and CSV files into Silver Parquet tables without making network requests.
7. **Bounded Concurrent Requests (`--max-concurrent-requests N`, opt-in)**:
   - Allows up to `N` (1-4) simultaneous requests per data provider; the default `1` keeps the sequential path. Hockey downloads club schedules and boxscores concurrently; soccer overlaps Football-Data/Understat/FPL and downloads FPL player summaries concurrently. Results, Silver tables and failure reporting are the same as a sequential run, and `Retry-After` is honored. The option also caps the existing football weather and MLB boxscore pools. Values outside 1-4 are rejected before any work starts. `refresh` is still sequential.

### Step 2: Run `sports-ml check-sources` or `sports-ml ingest`
Execute the appropriate command via bash:

```bash
# Verify live connectivity and schema contracts (NHL Hockey or EPL Soccer)
uv run sports-ml check-sources --sport hockey
uv run sports-ml check-sources --sport soccer

# Ingest all seasons from a starting year through the current active season
uv run sports-ml ingest --sport hockey --from-year 2023
uv run sports-ml ingest --sport soccer --from-year 2023

# Sync active season to date only
uv run sports-ml ingest --sport hockey --current-season
uv run sports-ml ingest --sport soccer --current-season

# Sync a specific date window (Hockey)
uv run sports-ml ingest --sport hockey --start-date 2024-10-10 --end-date 2024-10-24

# Backfill explicit seasons or a season range
uv run sports-ml ingest --sport hockey --seasons 2023-2026 --current-season
uv run sports-ml ingest --sport soccer --seasons 20232024,20242025 --current-season

# Reconcile local raw cache into Silver tables offline
uv run sports-ml ingest --sport hockey --offline
uv run sports-ml ingest --sport soccer --offline

# Opt in to bounded concurrent provider requests (1-4 per provider; default 1 = sequential)
uv run sports-ml ingest --sport soccer --current-season --max-concurrent-requests 4
```

### Refresh shortcut (ingest current season + retrain)
`uv run sports-ml refresh [--sport hockey|soccer|baseball|football] [--league mlb|npb|all]` ingests the *active season only* (hockey fetches every completed game lacking a cached boxscore; other sports refresh their season-level feeds, ignoring date options) and then retrains Stage 1 + Stage 2 on all completed Silver history. It does not accept `--from-year`; run `ingest --from-year` once first. Required-source failures fail the sport (no retraining); optional-feed failures only warn; the exit code is non-zero if any sport failed. `--max-concurrent-sports N` (1-4, default 4 capped at the CPU count; 1 forces sequential) refreshes up to N sports at once with the same per-sport outcomes, and `--max-concurrent-requests N` bounds requests per provider; a refresh of a sport that is already being refreshed is rejected.

### Step 3: Verify Silver Lakehouse Tables
After ingestion completes, verify the 4 canonical Silver Parquet tables under `data/silver/hockey/`:
- `games.parquet` (unique on `game_id`)
- `team_game_logs.parquet` (unique on `(game_id, team)`)
- `skater_game_logs.parquet` (unique on `(game_id, player_id)`)
- `goalie_game_logs.parquet` (unique on `(game_id, player_id)`)

Report the row counts, date range (`min(game_date)` to `max(game_date)`), and whether the user should run `/train-models` or `/predict-matchup` next.

## NFL Football (`--sport football --league nfl`)
- `uv run sports-ml check-sources --sport football --league nfl` probes the nflverse release assets and schema contracts.
- `uv run sports-ml ingest --sport football --league nfl --from-year 2018` (or `--current-season`, or `--start-date/--end-date`) fetches nflverse schedules, play-by-play, player stats, snap counts, injuries, depth charts and rosters into `data/raw/football/nflverse/`, then reconciles Silver tables under `data/silver/football/` (`games`, `team_game_logs`, `player_game_logs`, `qb_game_logs`, `team_week_availability`).
- Ingestion merges closing odds into the evaluation-only `market_*` columns of `games.parquet`: nflverse schedule lines first, then an optional `data/raw/odds/nfl_historical_odds.csv.gz`, then an optional `THE_ODDS_API_KEY` pre-game snapshot for unfinished games.
- Ingestion also writes `team_pbp_micro_logs.parquet` and `player_pbp_micro_logs.parquet` (neutral-situation pace/PROE, CPOE, pressure proxy, red-zone EPA, plus Next Gen Stats from 2016; earlier seasons carry `has_ngs = 0`).
- After the nflverse sync, ingestion caches Open-Meteo forecast weather for outdoor venues under `data/raw/football/weather/` (non-fatal on failure) and writes `snap_game_logs.parquet` (all-position snap shares used for position-group availability). Re-run ingestion after upgrading to populate both.
- `--offline` serves only already-cached nflverse assets (and skips the forecast sync) (seasons with no cached schedule are skipped); `--seasons` is not supported for football.
- `player_game_logs.parquet` carries Stage 2 usage columns (`completions`, `pass_air_yards`, `rec_air_yards`, `rz_targets`, `rz_carries`, `gl_carries`); re-run ingestion after upgrading so older Silver files gain them.
