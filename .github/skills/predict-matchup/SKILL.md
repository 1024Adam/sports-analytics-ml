---
name: predict-matchup
description: "Use when: running pre-game matchup predictions (`sports-ml predict`), generating Stage 1 calibrated win (`hockey`/`football`) or 3-way 1X2 (`soccer`) probabilities, projecting Stage 2 player stats (`--include-players`), predicting tonight's NHL/EPL slate, a specific matchup (`--matchup AWAY@HOME`), or a team's next N games (`--team` / `--games`), interpreting pre-prediction confidence warnings, or predicting every watched team's next game across sports (`predict --watched`)."
argument-hint: "Optional --sport (hockey|soccer), --team (e.g., COL or ARS), --games N, --date (YYYY-MM-DD), --matchup (e.g., TOR@BOS), --include-players..."
user-invocable: true
disable-model-invocation: false
---

# Predict Matchup Workflow (`/predict-matchup`)

## When to Use
- When the user invokes `/predict-matchup` or asks to predict tonight's NHL/EPL slate, a specific head-to-head matchup, or a team's next $N$ scheduled games.
- When running **Stage 1 only** (Mandatory Calibrated Game Win Probabilities & Expected Team Goals) or **Stage 1 + Stage 2** (`--include-players` for active roster skater & goalie stat projections).

---

## Step-by-Step Execution Procedure

### Step 1: Parse Target Date, Matchup/Team Filter & Stage Mode
Determine the user's desired prediction parameters:
1. **Sport (`--sport`)**: Defaults to `hockey`.
2. **Team Schedule Mode (`--team` / `-t`, `--games` / `-n`)**:
   - Pass `--team <TEAM>` (e.g., `COL`, `BOS`, `ARS`, `MCI`) to predict that team's next scheduled game.
   - Optionally pass `--games <N>` (or `-n <N>`) alongside `--team` to predict their next $N$ scheduled games in chronological order (defaults to `1`).
   - If `--date YYYY-MM-DD` is also provided with `--team`, it acts as the starting reference date (`from_date`).
3. **Date (`--date YYYY-MM-DD`)**: Defaults to today's UTC/local slate date if `--team` is omitted.
4. **Matchup Filter (`--matchup AWAY@HOME`)**: Optional (e.g., `TOR@BOS` or `BOS vs TOR`) when not using `--team`. If omitted, predicts all scheduled games on the target date.
5. **Stage 2 Player Projections (`--include-players` / `--no-include-players`)**:
   - Omit (or pass `--no-include-players`) when only Stage 1 game win probability is needed.
   - Pass `--include-players` when skater (`E[TOI]`, `E[G]`, `E[A]`, `E[PTS]`, `E[SOG]`, `P(1+ PT)`) and goalie (`E[SA]`, `E[SV]`, `E[GA]`, `E[SV%]`) projections are requested.
6. **Network Mode (`--offline`)**:
   - By default, `sports-ml predict` connects live to sync current-season completed games and schedules before predicting.
   - Pass `--offline` only if the user explicitly wants to predict strictly from already-cached local Silver Parquet tables.
7. **Concurrent Matchups (`--max-concurrent-matchups N`, default 4 capped at the CPU count)**:
   - Predicts up to `N` (1-4) matchups at once for slates, `--team --games N` and `--watched` (including `--today`); pass `1` to force sequential. Predictions, output order and ledger rows are identical to a sequential run (ledger writes are replayed in order); with `--today` every game is still re-checked against the live clock right before its own ledger write. Football always runs sequentially. Live lookups still obey a one-request-per-provider limit. Values outside 1-4 are rejected before any work starts.

### Step 2: Verify Model Bundle Availability
Check that a trained model bundle exists at `artifacts/<sport>/latest/metadata.json`:
- If `artifacts/hockey/latest/metadata.json` is missing (or if `--include-players` is requested but `stage2_model.pkl` is absent), run:
  ```bash
  uv run sports-ml train --sport hockey --include-stage2
  ```

### Step 3: Execute `sports-ml predict`
Run the appropriate CLI command via bash:

```bash
# Predict a team's next game or next N scheduled games
uv run sports-ml predict --sport hockey --team COL
uv run sports-ml predict --sport hockey --team COL --games 5
uv run sports-ml predict --sport soccer --team ARS --games 3

# Predict full slate for a date (Stage 1 Probabilities only)
uv run sports-ml predict --sport hockey --date 2026-10-25
uv run sports-ml predict --sport soccer --date 2026-10-25

# Predict a specific matchup with Stage 2 Player Stat Projections
uv run sports-ml predict --sport hockey --date 2026-10-25 --matchup TOR@BOS --include-players
uv run sports-ml predict --sport soccer --date 2026-10-25 --matchup MCI@ARS --include-players

# With --watched, up to 4 sports also sync and predict at once by default (--max-concurrent-sports 1 forces sequential)
# Matchups run up to 4 at once by default; force sequential with 1
uv run sports-ml predict --sport hockey --date 2026-10-25 --include-players --max-concurrent-matchups 1

# Predict offline using local cached Silver tables only
uv run sports-ml predict --sport hockey --date 2026-10-25 --matchup TOR@BOS --include-players --offline
uv run sports-ml predict --sport soccer --date 2026-10-25 --matchup MCI@ARS --include-players --offline
```

### Step 4: Interpret Output & Confidence Warnings
Present the results clearly to the user:
1. **Stage 1 Summary**: Report the Stage 1 table columns: `Date`, `Matchup`, `P(Away)`, `P(Home)` (and `P(Draw)` for soccer).
2. **Confidence & Lineup Warnings**: Highlight any surfaced warnings:
   - **Starting Goalie Status**: Whether each starter is `CONFIRMED` (`CONFIRMED_NHL_OFFICIAL` / `CONFIRMED_MORNING_SKATE`) or `PROJECTED_HEURISTIC`.
   - **Data Freshness**: Whether MoneyPuck $xG$ data is current or using the NHL API boxscore fallback (`has_moneypuck_xg = False`).
   - **Prior Shrinkage Flags**: Early-season teams ($n < 8$ games) or low-sample goalies ($n < 15$ starts) where Bayesian prior shrinkage carries $>50\%$ weight.
3. **Stage 2 Player Projections (if `--include-players`)**: Present the per-team breakdown (Away team then Home team) across **Forwards**, **Defencemen**, and **Goalies** (`E[PTS]`, `E[G]`, `E[A]`, `E[SOG]`, `E[TOI]`, `P(1+ G)`, `P(1+ PT)` for all expected skaters, and `Status`, `E[SA]`, `E[GA]`, `E[SV]`, `E[SV%]` for starting goalies).
4. **Audit Ledger Note**: Confirm that the prediction was appended to `data/predictions/hockey_predictions.parquet` for future scoring via `/evaluate-and-score`.

## NFL Football (`--sport football`)
NFL slates are weekly, so football adds `--season` and `--week` (both default to the earliest not-yet-final game):
```bash
uv run sports-ml predict --sport football --offline                                  # upcoming week, Stage 1
uv run sports-ml predict --sport football --season 2026 --week 9 --matchup KC@BUF --include-players
uv run sports-ml predict --sport football --team KC --games 3                        # next 3 scheduled games
uv run sports-ml predict --sport football --date 2026-11-08                          # all games on a date
```
- Output: `P(Away)` / `P(Home)`, projected score and margin/total, a QB matchup card (starter, `P(starts)`, status) and, with `--include-players`, QB / RB / WR / TE projection tables with `P(Anytime TD)` (reconciled to the Stage 1 expected score, opportunity-conserving).
- Warnings to relay: `CONFIRMED_QB`, `PROBABLE_QB`, `QB_UNCERTAIN`, `BACKUP_QB`, `EARLY_SEASON_SHRINKAGE`, `DEBUT_OR_NEW_QB_PRIOR`, `NEUTRAL_OR_INTERNATIONAL_SITE`, `KEY_OFFENSIVE_PLAYER_OUT`, `STAGE1_ONLY_NO_PLAYER_DATA`.
- Starters come from the 2-tier resolver (confirmed / depth chart minus inactives, else depth chart + injury report); predictions append to `data/predictions/football_predictions.parquet` (and `football_player_predictions.parquet` with `--include-players`).

## Watchlist (`predict --watched`)
Use this when the user wants "my teams" across sports instead of naming a sport:
```bash
uv run sports-ml watchlist add --sport hockey --team COL        # also: soccer ARS, baseball LAD/OAK (-> ATH), football KC
uv run sports-ml watchlist list
uv run sports-ml predict --watched                           # alias: predict watched
uv run sports-ml predict --watched --games 3 --include-players --offline
uv run sports-ml predict --watched --debug                   # stream sync/timing progress (-d on any predict)
uv run sports-ml predict --watched --today                   # every watched-team game on the local calendar day
```
- `--today` (only with `--watched`; rejects `--games`) shows all of today's watched-team games, including started/finished ones. Games not yet started get a normal pregame prediction (recorded once); started/final/postponed/cancelled games show status plus the latest *verified* pregame ledger row (labelled historical), else `no verified pregame prediction`. It never generates a prediction for a started game, treats a missing kickoff as `UNRELIABLE_KICKOFF`, and warns visibly when a live sync failed (cached schedules may be incomplete). No watched-team games today is a successful empty result.
- Entries are keyed by `(sport, league, team)` and stored in `config/watchlist.toml` (git-ignored; `SPORTS_ML_WATCHLIST_FILE` overrides the path). An empty list prints a hint and exits 0.
- `--watched` cannot be combined with `--sport`, `--team`, `--matchup`, or `--date`; `--games N` (default 1), `--include-players`, and `--offline` apply to every sport.
- Output: ONE chronological table across all sports (columns Date (local), Sport, League, Matchup, Prediction, P(Away), P(Home); a P(Draw) column appears only when a soccer/NPB row has draws; `--verbose` adds expected score). Per-sport extras (`--include-players` Stage 2 tables, `--show-warnings`, football QB cards) print after it. Same table with `--today`. Predictions are produced by the same `predict_team_next_games` calls and ledger appends as `predict --sport X --team Y --games N`.
- Relay `SKIPPED` rows to the user: `NO_UPCOMING_GAME`, `NO_TRAINED_ARTIFACTS` (run `/train-models` for that sport), or `SOURCE_UNAVAILABLE` (run `/ingest-data`). The exit code is non-zero only when every watched team failed.
