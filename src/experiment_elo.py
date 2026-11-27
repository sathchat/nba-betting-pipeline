
from pathlib import Path
from collections import defaultdict
from itertools import product, groupby
import csv
import math
import duckdb

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "nba.duckdb"
OUTPUT = ROOT / "data" / "results" / "elo_experiments.csv"

STARTING_ELO = 1500.0
ELO_SCALE = 400.0

DEVELOPMENT_START = 2015
DEVELOPMENT_END = 2024
FINAL_TEST_SEASON = 2025

K_VALUES = [8, 12, 16, 20, 24, 32]
HOME_VALUES = [40, 60, 80, 100]
RETENTION_VALUES = [0.50, 0.65, 0.75, 0.85, 1.00]

BASELINE = (20, 70, 0.75)


# ==========================================
# LOAD DATA ONCE
# ==========================================

con = duckdb.connect(str(DB_PATH), read_only=True)

try:
    games = con.execute("""
        SELECT
            game_id,
            season_start_year,
            game_date,
            MAX(CASE WHEN is_home THEN team_id END),
            MAX(CASE WHEN NOT is_home THEN team_id END),
            MAX(CASE WHEN is_home THEN CAST(won AS INT) END)
        FROM regular_season_team_games_corrected
        WHERE season_start_year < ?
        GROUP BY game_id, season_start_year, game_date
        ORDER BY season_start_year, game_date, game_id
    """, [FINAL_TEST_SEASON]).fetchall()
finally:
    con.close()

print(f"\nLoaded {len(games):,} games before the final test season.")

# Group games into seasons, then dates.
# All games on one date are predicted before any
# results from that date update the Elo ratings.

seasons = []

for season, season_iter in groupby(games, key=lambda g: g[1]):
    season_games = list(season_iter)

    teams = set()
    for g in season_games:
        teams.add(g[3])
        teams.add(g[4])

    dates = [
        list(day_iter)
        for _, day_iter in groupby(
            season_games, key=lambda g: g[2]
        )
    ]

    seasons.append((season, teams, dates))


# ==========================================
# RUN ONE ELO CONFIGURATION
# ==========================================

def evaluate_elo(k_factor, home_advantage, retention):
    ratings = {}
    last_season = {}
    metrics = defaultdict(
        lambda: {
            "n": 0,
            "log_loss": 0.0,
            "brier": 0.0,
            "correct": 0
        }
    )

    for season, teams, dates in seasons:

        # Apply regression toward 1500 once
        # at the start of each season.
        for team in teams:
            if last_season.get(team) == season - 1:
                ratings[team] = (
                    STARTING_ELO
                    + retention * (
                        ratings[team] - STARTING_ELO
                    )
                )
            else:
                ratings[team] = STARTING_ELO

        for daily_games in dates:
            changes = defaultdict(float)

            for game in daily_games:
                _, _, _, home_id, away_id, actual = game

                difference = (
                    ratings[home_id]
                    + home_advantage
                    - ratings[away_id]
                )

                probability = 1.0 / (
                    1.0 + 10.0 ** (
                        -difference / ELO_SCALE
                    )
                )

                # Score only development seasons.
                if DEVELOPMENT_START <= season <= DEVELOPMENT_END:
                    m = metrics[season]

                    p = min(
                        max(probability, 1e-15),
                        1.0 - 1e-15
                    )

                    m["n"] += 1
                    m["log_loss"] -= (
                        actual * math.log(p)
                        + (1 - actual) * math.log(1 - p)
                    )
                    m["brier"] += (probability - actual) ** 2
                    m["correct"] += int(
                        (probability >= 0.5) == bool(actual)
                    )

                # Always update Elo chronologically,
                # including earlier historical seasons.
                change = k_factor * (
                    actual - probability
                )

                changes[home_id] += change
                changes[away_id] -= change

            for team, change in changes.items():
                ratings[team] += change

        for team in teams:
            last_season[team] = season

    total_games = sum(m["n"] for m in metrics.values())

    if total_games == 0:
        raise ValueError("No development games available.")

    # Equal-weight average across development seasons.
    season_log_losses = [
        m["log_loss"] / m["n"]
        for m in metrics.values()
    ]

    return {
        "k_factor": k_factor,
        "home_advantage": home_advantage,
        "season_retention": retention,
        "games": total_games,
        "mean_season_log_loss": (
            sum(season_log_losses) / len(season_log_losses)
        ),
        "pooled_log_loss": (
            sum(m["log_loss"] for m in metrics.values())
            / total_games
        ),
        "brier": (
            sum(m["brier"] for m in metrics.values())
            / total_games
        ),
        "accuracy": (
            sum(m["correct"] for m in metrics.values())
            / total_games
        ),
        "worst_season_log_loss": max(season_log_losses),
    }


# ==========================================
# PARAMETER SEARCH
# ==========================================

configurations = list(product(
    K_VALUES,
    HOME_VALUES,
    RETENTION_VALUES
))

# Add current baseline, which uses home advantage 70.
if BASELINE not in configurations:
    configurations.append(BASELINE)

print(
    f"Testing {len(configurations)} Elo configurations..."
)
print("Final test season excluded.\n")

results = []

for i, (k, home, retention) in enumerate(
    configurations, start=1
):
    result = evaluate_elo(k, home, retention)
    results.append(result)

    if i % 20 == 0 or i == len(configurations):
        print(
            f"Completed {i}/{len(configurations)} configurations"
        )

# Rank by average season log loss.
results.sort(key=lambda r: r["mean_season_log_loss"])

# ==========================================
# SAVE RESULTS
# ==========================================

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT.open(
    "w", newline="", encoding="utf-8"
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=list(results[0].keys())
    )
    writer.writeheader()
    writer.writerows(results)

# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\n=== TOP 10 ELO CONFIGURATIONS ===")
print(
    "Rank | K | Home | Retention | "
    "Mean log loss | Brier | Accuracy"
)

for rank, r in enumerate(results[:10], start=1):
    print(
        f"{rank:>4} | "
        f"{r['k_factor']:>2} | "
        f"{r['home_advantage']:>4} | "
        f"{r['season_retention']:.2f} | "
        f"{r['mean_season_log_loss']:.5f} | "
        f"{r['brier']:.5f} | "
        f"{r['accuracy']:.2%}"
    )

baseline_result = next(
    r for r in results
    if (
        r["k_factor"],
        r["home_advantage"],
        r["season_retention"]
    ) == BASELINE
)

best = results[0]

print("\n=== BASELINE VS BEST ===")

print(
    f"Baseline mean season log loss: "
    f"{baseline_result['mean_season_log_loss']:.5f}"
)
print(
    f"Best mean season log loss: "
    f"{best['mean_season_log_loss']:.5f}"
)

improvement = (
    baseline_result["mean_season_log_loss"]
    - best["mean_season_log_loss"]
)

print(f"Log-loss improvement: {improvement:.5f}")

print(f"\nResults saved to: {OUTPUT}")
print("\nElo parameter experiment complete!")
