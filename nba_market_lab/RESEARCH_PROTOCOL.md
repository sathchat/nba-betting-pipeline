# Pre-registered Phase 1 comparison protocol (draft)

## Aim

Identify whether the model has a stable, economically meaningful advantage
against realistically available NBA pregame prices, and which of three core
markets supports the largest **reproducible** advantage. "No edge detected" is
a fully acceptable research conclusion.

## Comparable conditions

**Population:** NBA regular-season games in season-start years 2020–2024,
restricted to verified final scores and historical timestamped odds. Models
may train on seasons back to 2015. The 2019 validation fold initializes OOS
calibration. Season-start-year 2025 is the untouched final holdout.

**Information clock:** 60min before tipoff, game-level features must be known
by that time. Odds snapshot within 15min before that time, quote update no
older than 120min. The feature engineering team must audit whether each
rolling/experience variable could have been known then. Historical game
schedule changes can create accidental timestamp errors; log exceptions.

**Book:** single fixed `draftkings` (replace only via coverage decision based
on data availability, not development ROI). No hindsight best-book selection.

**Markets:** two-way full-game h2h, standard team spreads, full-game totals.
Reject unsupported alternatives (quarter/half, player props, 3-way markets).
Only accept correctly paired selections/lines from same market snapshot.

**Targets:** game winner, home-away point margin, combined final points.
Separate models; feature families V3 and V3+structural+experience initially.
Only compare regression MAE with other margin predictors and totals MAE with
other totals predictors. For cross-market comparison use bookmaker-adjusted
calibration, logloss/Brier, expected value, realized ROI, CLV (where
comparable), counts, and year-by-year stability.

**Price/EV:** American odds converted to net payout on $1 stake, no-vig
book probabilities computed by normalizing the contemporaneous two-sided
implied probabilities. Spread and total modeled P(win/push/loss) estimated
via discretized normal around point forecast, sigma from older out-of-sample
folds. Push profit=0. No bets if modeled EV < 0.025. No more than one side
per game × market × selected feature group. Simulated wagers only.

**Comparison sets:** all eligible events for each market; separately,
intersection of games on which all three markets have paired snapshots.
Track how many games and sportsbooks failed coverage. Market win probabilities
are scored *conditioned on no push* for fair binary bookmaker comparison.

**Time series:** training 2015..(year-1), validate year 2019..2024.
Moneyline calibration for year T fitted on raw past OOS probabilities from
2019..(T-1). Margin/total uncertainty for T likewise from prior residuals.
2019 seeds this history and is excluded from the comparative headline.
No data from reporting-year future or reserved test year are consulted.

**Null hypothesis:** no demonstrated positive net betting edge after fair
market prices, uncertainty, and strategy-selection bias. Expected-value
predictions are not proof of correct calibration, and realized ROI is noisy.

**Significance:** date-cluster exploratory 95% bootstrap interval for ROI,
seasonal splits, and comparison against market-implied calibration. A
positive development ROI is insufficient to declare a real edge. Small
sample sizes, line shopping, variable availability, market-size limits,
competing hypotheses and multiple tests must be disclosed. Date bootstrap
is NOT a correction for trying many configurations.

**Final decision:** preselect one market, book, cutoff, feature set,
objective, trained model, selection rule and threshold based solely on
2019–2024 development information. Only then unseal season 2025, score once,
measure realized return and appropriately clustered uncertainty. If
performance fails, acknowledge failure; do not backfit the holdout.

## Known methodological limitations of the v0.1 build

- The rounded-normal residual distribution assumes homogeneous variance;
  large favorites and high-total games may be systematically miscalibrated.
- Real-life injury updates and line availability at -60min must be audited.
- A final-score-derived 'Elo' if later added must not include postgame data.
- The bare moneyline classifier does not incorporate the historical
  Elo+XGBoost blend; compare explicitly before choosing architecture.
- CLV currently only measures same-line movement, not line-adjusted economic
  CLV. Missing comparables must stay missing.
- Backtest assumes quotes were actually placeable; API snapshots only prove
  observed provider data, not bookmaker account access, limits, or slippage.
- The 2.5% EV threshold is illustrative; the architecture is intentionally
  a **research baseline**, not production-grade auto-wagering software.
