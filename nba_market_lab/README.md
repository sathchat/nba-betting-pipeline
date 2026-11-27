# NBA Market Lab — moneyline, spreads, totals

**Status: research code, NOT a demonstrated betting edge.** The package is an
add-on to the existing NBA DuckDB / feature-engineering project. It does not
replace the old `src/` scripts or modify `nba.duckdb`. It places no bets.

## What is built

Three simultaneous, chronologically honest predictions for each game:

| Market | Model target | How a historical bet is priced |
|---|---|---|
| Moneyline (`h2h`) | `home_score > away_score` | Calibrated `P(home wins)` against American odds |
| Spread (`spreads`) | `home_score - away_score` | A discretized-normal margin distribution yields P(win/push/loss) at the quoted handicap |
| Total (`totals`) | `home_score + away_score` | A discretized-normal total distribution yields P(win/push/loss) at the quoted total |

The moneyline uses XGBClassifier. Spreads/totals use separate XGBRegressor
models. We fit the same feature group and training seasons across all markets.
The regression-error distributions are **initial working assumptions**, not
fully validated probability calibrations. Their scale is fit from earlier,
chronologically held-out validation folds, never from the evaluation season.

### Feature groups

Uses schema differences across your existing tables:

- `v3`: columns from `model_features_v3` (excluding labels/metadata)
- `v3_struct`: V3 plus columns introduced by V4 structural features
- `v3_exp`: V3 plus V4 experience additions
- `core`: V3 plus structural and experience additions

`core` **does not** silently include all thousands of ranked/flow features.
Their value for the new regression targets remains unproven. Inspect the
produced manifest and leakage audit before trusting the feature set.

## Installation (Windows PowerShell, from repository root)

1. Extract the zip and copy its `market_lab/`, `scripts/`, `tests/`,
   `examples/`, `requirements-market-lab.txt`, and markdown files into
   `C:\Users\sathv\nba-betting-pipeline`. Make sure `market_lab/` is directly
   inside that directory. **Do not overwrite the existing `src/` files.**
2. In Cursor's terminal, from the repository root:

```powershell
cd C:\Users\sathv\nba-betting-pipeline
python -m pip install -r requirements-market-lab.txt
python -m pytest -q
python scripts\run_market_lab.py inspect --db data\nba.duckdb
```

The inspect step is **read-only**. It creates a manifest in
`data/results/market_lab/feature_manifest.json`, showing the actual feature
columns. Expected rough group sizes, subject to table schema:
`v3 ~311`, `core ~2446`. If either differs substantially, investigate first
with the included Cursor audit prompt; do NOT automatically assume that
column names/types match historical scripts.

## Phase A — run the 3 predictive targets, with no odds yet

```powershell
python scripts\run_market_lab.py run --db data\nba.duckdb --groups v3 core --out data\results\market_lab
```

This fits 3 models × 2 groups × 6 historical validation seasons (2019–2024).
Model training may take several minutes depending on machine specifications.
2019 supplies out-of-sample calibration history. The primary research report
covers 2020–2024. The season starting **2025 is never trained or scored**.

If `games` is not available in DuckDB, add `--games-csv "C:\...\Games.csv"`.
The metadata loader knows the raw `Games.csv` columns `gameId`,
`gameDateTimeEst`, `homeScore`, `awayScore`, `hometeamCity`, `hometeamName`, etc.
It interprets naive `gameDateTimeEst` as America/New_York local time; verify
this against the API's `commence_time` before relying on odds matching.

Quick smoke check with fewer boosted trees and just one report year:

```powershell
python scripts\run_market_lab.py run --db data\nba.duckdb --groups v3 --n-estimators 15 --last-report 2020 --out data\results\market_lab_smoke
```

**Note**: If you already use DuckDB with a modified schema, run `inspect`
and paste the summary into Cursor alongside `CURSOR_AUDIT_PROMPT.md` before
running the full comparison.

## Phase B — odds data, indispensable for testing any monetary edge

**No real historical odds are included.** `examples/odds_snapshot_example.json`
is made-up test data and must NEVER be treated as historical evidence.

Accepted input options:

- A directory of The Odds API v4 **historical featured-market snapshot** JSON
  responses (top-level `timestamp`, `data`).
- A normalized CSV with the columns in `ODDS_CONTRACT.md`.

For The Odds API, historical moneyline/spread/total snapshots begin in June
2020 and are paid-only. The service returns the closest snapshot at or before
the requested time, so actual returned `timestamp` must be checked. Do **not**
assume a snapshot at noon or a closing line can be used as a 60-minute quote.
Official docs: https://the-odds-api.com/historical-odds-data/

Prepare a **small pilot** request plan using your existing `Games.csv`:

```powershell
python scripts\run_market_lab.py plan-odds --games-csv "C:\path\to\Games.csv" --first-season 2024 --last-season 2024 --from-date 2024-11-01 --to-date 2024-11-03 --out data\odds_pilot_request_plan.txt
```

This prints the requested snapshot count and indicative quota cost and makes
**no API calls**. Historical queries are often ~10 credits × 3 markets × 1
region per request, but verify your vendor's current billing. In a 2024
Games.csv pilot, a single week may require dozens of requests because teams
start at different times; a whole season can be expensive.

Try one **dry run** — again NO real API request:

```powershell
python scripts\run_market_lab.py fetch-odds --timestamps-file data\odds_pilot_request_plan.txt --max-requests 2 --out data\odds_snapshots
```

Only if you already have a paid account, understand the quota, and choose to
spend your own credits, set an environment variable and explicitly opt in:

```powershell
$env:ODDS_API_KEY = "YOUR_OWN_API_KEY"
python scripts\run_market_lab.py fetch-odds --timestamps-file data\odds_pilot_request_plan.txt --max-requests 2 --execute-paid-api --out data\odds_snapshots
```

Keep `ODDS_API_KEY` out of Git. Each file is cached; a repeated download is
skipped. The current fetcher is deliberately capped at 50 requests per run,
with default `--max-requests 10`. **Do not fetch a full season yet.** Confirm
bookmaker availability and match rates on a pilot before committing credits.

Inspect normalized schema:

```powershell
python scripts\run_market_lab.py normalize-odds --input data\odds_snapshots --out data\historical_odds_normalized.csv
```

A real `DraftKings` quote should be coded under provider key `draftkings`.
There is no fall-back to another sportsbook if it is missing: that would
introduce post-hoc selection of books.

## Phase C — compare archived markets without retraining

Given actual archival quotes from the 60-minute-before-tipoff snapshots:

```powershell
python scripts\run_market_lab.py evaluate --predictions data\results\market_lab\walkforward_predictions.csv --odds data\odds_snapshots --bookmaker draftkings --cutoff-minutes 60 --snapshot-max-age 15 --quote-max-age 120 --ev-threshold 0.025 --out data\results\market_lab_with_odds
```

Or use the integrated `run ... --odds data\odds_snapshots` command.

The backtester accepts only **paired market quotes** from the *same* book and
snapshot: home/away moneylines, mirrored team spreads, or matching over/under
total. Every observation must be seen in the 15 minutes ending at the fixed
cutoff, and both sides' last-update times must be no more than 120 minutes old.
If no quotes pass these standards, it stops rather than inventing prices.

One side max per game per market, flat $1, best model-EV side *before viewing
results*, only if modeled EV ≥ 2.5%. A push returns the stake (zero profit).
The 2.5% rule is an example **predeclared development policy**, not a proven
profitable threshold. Any change to it constitutes further model selection.

## Outputs

`data/results/market_lab/` contains:

| File | Meaning |
|---|---|
| `walkforward_predictions.csv` | OOS winner probability, expected margin/total, prior-year residual sigmas |
| `model_by_season.csv` | Per-season Brier/logloss (winner), MAE/RMSE (margin/total) |
| `all_side_quotes_and_probabilities.csv` | Every valid line, side, model win/push/loss probability, implied/no-vig probability, model EV |
| `simulated_bets.csv` | Predeclared opportunities that pass minimum EV |
| `market_vs_model_scoring.csv` | Model vs no-vig bookmaker logloss and Brier **on same quoted games**, excluding pushes |
| `market_probability_scores_by_season.csv` | Market probability comparisons by year |
| `market_calibration_by_decile.csv` | Empirical event rate vs predicted probabilities |
| `bet_summary_full_coverage.csv` | ROI, bets, units, by market/group |
| `bet_summary_common_games.csv` | ROI on intersection where all 3 market quotes exist |
| `bet_summary_by_season.csv` | Yearly bet performance |
| `bet_summary_common_games_by_season.csv` | Yearly ROI for common games |
| `audit.json` | Match counts, exclusions, timing and configuration |

When additional snapshots within five minutes of tipoff are present, output
also contains `closing_fair_probability_move`. It is **a partial, same-line
market-movement diagnostic**, NOT general closing-line value: a changed spread
or total has no directly comparable price and is left null.

## Quality and integrity controls

- Never touches the 2025–26 reserved final season. `inspect` may read table
  metadata but not holdout outcomes.
- Removes unresolved problematic game IDs `20400090`, `21000028`,
  `22400627`, `22400988`, plus invalid/tied-score records.
- Treats game starts as Eastern when raw strings are naive; require a timezone
  alignment audit against a sample of real provider events.
- Does not assume opening odds, closing odds, and prices one hour before tipoff
  are interchangeable.
- Labels synthetic fixture data. The program cannot demonstrate an edge
  without independently verified, historical pregame quotes.
- Uses prior out-of-sample fold predictions for probability/uncertainty
  calibration; games from the same season never calibrate each other.
- Reports both full-market coverage and matched/common-game coverage.
- Resamples ROI by game date (correlated betting outcomes) for exploratory
  confidence intervals, *without* a multiple-testing correction.
- Captures proper NBA push settlement for integer-valued spreads and totals.

## Next work needed before asserting a market edge

1. Run `inspect` in **your actual project** and reconcile feature list / game
   dates / point-in-time feature availability. This container does not contain
   your local `nba.duckdb`; a schema match has not been proven here.
2. Decide a realistically obtainable historical bookmaker dataset and verify
   pilot coverage. **Do not purchase bulk data until a pilot succeeds.**
3. Expand model calibration beyond the initial rounded-normal assumption;
   test empirical residual shapes, line-specific calibration, conditional
   variance, lineup availability, and model-vs-book logloss by season.
4. Compare to existing XGBoost + Elo blended moneyline results under the same
   game cohort and market odds — the new bare classifier is **not** assumed to
   outperform your previous leading moneyline model.
5. Freeze market, bookmaker, cutoff, features, parameters, bet sizing,
   thresholds, and reporting BEFORE a single 2025–26 final evaluation.
6. If multiple experimental strategies are searched, use a selected-strategy
   holdout and apply appropriate multiple-testing caution. A positive
   development ROI is not proof of a repeatable advantage.

## Tests

```powershell
python -m pytest -q
```

Unit tests cover odds arithmetic, moneyline/spread/total settlement, exact
integer-line pushes, event matching, paired snapshots, timestamp staleness,
feature-group provenance, excluded corrupt IDs, final-season protection,
and restricted same-line closing movements. They do **not** substitute for a
live-project integration test against your DuckDB.

## Stage 2

See `STAGE2_PLAYER_PROPS.md`. Player props have a fundamentally different unit
of analysis (player × game × stat × line × book × timestamp) and are excluded
from the Phase 1 market selection competition.
