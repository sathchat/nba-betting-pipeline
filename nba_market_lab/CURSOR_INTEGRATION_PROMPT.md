# Cursor prompt — implement audited fixes after approval

Only AFTER reviewing the Cursor Audit Prompt findings, paste:

---

The `market_lab/` package has been added to this existing NBA project.
Please integrate the minimum required changes identified in the preceding
read-only audit. Preserve all existing `src/` scripts and data; do not
rerun feature engineering without approval. Do not use 2025–26 outcomes
for model fitting, calibration, threshold selection, or model ranking.

Implement the following in small, reviewable increments:

1. Fix specific schema column mismatches in `market_lab/source.py` according
   to the audited DuckDB metadata. Use explicit column names, no blind guesses.
2. Validate Game ID and historic Eastern tipoff against existing games;
   remove actual score metadata from candidate pregame columns.
3. Preserve `v3`, `v3_struct`, `v3_exp`, `core` group membership. Before
   refitting, print feature counts and show differences from expected.
4. Run `python -m pytest -q` and fix any failing tests with explanations.
5. Run `python scripts/run_market_lab.py inspect` read-only and then one
   short smoke experiment using `--groups v3 --n-estimators 15
   --last-report 2020`.
6. Show smoke-test outputs: game counts, year, missing feature % by group,
   win logloss, margin MAE/RMSE, total MAE/RMSE, and first 5 prediction rows
   with no hidden postgame predictors.
7. Do not attempt to simulate wagers until actual historical odds from a
   pregame snapshot are supplied; no synthetic results may enter production
   market comparison reports. No API calls or purchases without permission.

Document every modified file and why, and await approval before launching
full 2019–2024 walk-forward experiments.

---
