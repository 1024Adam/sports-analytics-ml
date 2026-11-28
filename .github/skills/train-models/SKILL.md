---
name: train-models
description: "Use when: building pre-game Gold feature tables (`sports-ml features build`) or training production Stage 1 and Stage 2 model bundles (`sports-ml train`) for `--sport hockey`, `--sport soccer`, or `--sport football`, updating model artifacts in `artifacts/<sport>/`, or refreshing SHA-256 schema fingerprints (`metadata.json`)."
argument-hint: "Optional --sport (hockey|soccer), --include-stage2, --version <tag>, or features-only..."
user-invocable: true
disable-model-invocation: false
---

# Train Models & Build Features Workflow (`/train-models`)

## When to Use
- When the user invokes `/train-models` or asks to build Gold features, fit Stage 1 (Calibrated Win Probability) and/or Stage 2 (Player Matchup Stat Projection) models, or resolve a `SchemaMismatchError` after feature changes.

---

## Step-by-Step Execution Procedure

### Step 1: Verify Silver Data Availability
Check that `data/silver/hockey/games.parquet` and `data/silver/hockey/team_game_logs.parquet` exist and contain completed (`FINAL`) games:
- If Silver tables are missing, run `/ingest-data` (`uv run sports-ml ingest --sport hockey --current-season`) first.

### Step 2: Rebuild Pre-Game Gold Features (Optional Standalone or Auto-Chained)
- If the user only wants to recompute the leak-free Gold feature tables (`data/gold/hockey/stage1_game_features.parquet` and `stage2_player_features.parquet`) without training models, run:
  ```bash
  uv run sports-ml features build --sport hockey
  ```
- Otherwise, `sports-ml train` automatically builds/updates the Gold feature tables before fitting the models.

### Step 3: Run `sports-ml train`
Choose whether to include Stage 2 player projection models (`--include-stage2` is recommended so both Stage 1 and Stage 2 are ready for inference):

```bash
# Train both Stage 1 and Stage 2 models (Hockey or Soccer)
uv run sports-ml train --sport hockey --include-stage2 --version v1
uv run sports-ml train --sport soccer --include-stage2 --version v1

# Train Stage 1 only
uv run sports-ml train --sport hockey --no-include-stage2 --version v1
uv run sports-ml train --sport soccer --no-include-stage2 --version v1
```

### Shortcut: `sports-ml refresh`
`uv run sports-ml refresh [--sport hockey|soccer|baseball|football]` ingests the active season and then runs the equivalent of `train --include-stage2` on all completed Silver history for each sport. Stage 2 is mandatory there: if it cannot be trained, nothing is published and the previous `latest` bundle stays loadable. Bundles (versioned and `latest`) are now staged, validated, and swapped in together, so `train` also no longer leaves a stale `stage2_model.pkl` after a Stage 1-only run.

### Step 4: Inspect Saved Bundle & `metadata.json` Fingerprint
Read `artifacts/hockey/latest/metadata.json` and summarize for the user:
1. **Model Version & Git Commit SHA**: `model_version`, `git_commit_sha`.
2. **Training Coverage**: `min_event_date`, `max_event_date`, and `total_events`.
3. **Schema Fingerprints**: `schema_sha256` (Stage 1) and `stage2_schema_sha256` (Stage 2, if enabled).
4. **Validation Metrics**: `log_loss`, `brier_score`, `ece`, and `accuracy`.

## NFL Football (`--sport football`)
```bash
uv run sports-ml features build --sport football --league nfl      # Stage 1 + Stage 2 Gold parquet
uv run sports-ml train --sport football --include-stage2 --version v1
```
- `features build` writes `data/gold/football/stage1_features.parquet` and `stage2_features.parquet` (player rows: actual participants for completed games, recent contributors for upcoming games).
- Stage 1 Gold also carries Milestone 27 environment columns (forecast or flagged observed-proxy weather, wind/cold/precipitation penalties) and position-group availability indices (OL, pass rush, secondary, skill, `qb_p_starts`); rebuild features after re-ingesting to pick them up.
- Stage 1 also gets five micro matchup diffs (`diff_proe`, `diff_pressure_rate_edge`, `diff_neutral_pace`, `diff_red_zone_epa`, `diff_cpoe_vs_coverage`) and Stage 2 gets `yprr` / `rush_yards_over_expected_per_att`; re-ingest before rebuilding features so the micro logs exist (without them the columns are league priors flagged `*_is_imputed`).
- `train` fits `Stage1FootballGameModel` on all completed games and, with `--include-stage2`, `Stage2FootballPlayerModel` (conditioned on in-sample Stage 1 scores) and saves a fingerprinted bundle to `artifacts/football/<version>/` and `latest/` (Stage 2 gets its own `stage2_schema_sha256`). Without `--include-stage2` the bundle is Stage 1 only.
