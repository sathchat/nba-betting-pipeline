# Cursor prompt — READ ONLY audit before integration

Paste the following to Cursor Agent from the root of `nba-betting-pipeline`:

---

You are auditing an existing Python + DuckDB NBA prediction pipeline before
integrating a NEW market comparison module. DO NOT modify files, rewrite
scripts, delete rows, retrain models, touch 2025 holdout game outcomes, run
bulk jobs, make paid API calls, or infer columns that do not exist.

Inspect only relevant source code and read-only DuckDB metadata for:

- `data/nba.duckdb`
- `src/build_database.py`, `src/build_seasons.py`, `src/build_elo.py`
- `src/build_structural_change_features.py`
- `src/build_player_experience_features.py`
- `src/compare_v4_feature_groups.py`
- `src/compare_v4_feature_isolation.py` and any current tuning scripts
- `market_lab/source.py`, `market_lab/models.py`, `market_lab/odds.py`

Produce a short evidence-based report, quoting exact file/function names,
SQL table names, and schema columns only where observed:

1. Confirm exact schemas and `game_id` / season-key types in
   `model_features_v3`, `model_features_v4_ranked`,
   `model_features_v4_structural`, `model_features_v4_experience`, `games`,
   `regular_season_team_games_corrected`.
2. Confirm whether the intended V3 311 + structural 423 + experience 1712
   feature-column deltas reproduce the intended 2,446 predictors. Flag
   target/ID leakage or accidental exclusion of valid derived features.
3. Determine whether `games.gameDateTimeEst` is local ET and whether any
   historical game start times appear wrong, missing, postponed, or duplicated.
   DO NOT inspect 2025 holdout scores.
4. Confirm reliable home/away score fields and why the four suspect
   game IDs `20400090`, `21000028`, `22400627`, `22400988` need exclusion or
   corrected scores. Flag known nonregular or cup-final games.
5. Audit whether every candidate pregame feature uses **only completed games
   prior to tipoff**, with no same-game leakage. For the new goal, also
   check for totals- and scoring-margin-related leakage, not only winner labels.
6. Report historical availability by season for the four feature groups,
   without using holdout outcomes. Flag missing standard/extended game-control
   features in early seasons and observed-career-vs-full-career differences.
7. Inspect exact Python environment versions and whether requirements
   and `import duckdb`, `import xgboost`, `import scipy` work.
8. Run ONLY lightweight unit tests / the read-only inspect command if safe.
   List ALL integration failures and exact recommended edits; DO NOT apply
   them until instructed.

Return: (A) blockers, (B) verified schema/feature counts, (C) required
minimal code patches, (D) command to run a 2020 one-year smoke test, and
(E) a read-only SQL query proving no 2025 games enter model training.

---
