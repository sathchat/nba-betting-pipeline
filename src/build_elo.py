
from pathlib import Path
from collections import defaultdict
from itertools import groupby
import math

import duckdb
import pandas as pd


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "nba.duckdb"

STARTING_ELO = 1500.0
K_FACTOR = 20.0
HOME_ADVANTAGE = 60.0
SEASON_RETENTION = 0.65
ELO_SCALE = 400.0

# Reserve 2025-26 for final model evaluation.
DEVELOPMENT_START = 2015
DEVELOPMENT_END = 2024
FINAL_TEST_SEASON = 2025


# ==========================================
# 2. ELO FUNCTIONS
# ==========================================

def win_probability(home_elo, away_elo):
    """Calculate the home team's predicted win probability."""

    rating_difference = (
        home_elo + HOME_ADVANTAGE - away_elo
    )

    return 1.0 / (
        1.0 + 10.0 ** (-rating_difference / ELO_SCALE)
    )


def calculate_metrics(rows):
    """Evaluate Elo predictions against actual outcomes."""

    if not rows:
        return None

    total = len(rows)
    total_log_loss = 0.0
    total_brier = 0.0
    correct_predictions = 0

    for row in rows:
        actual = row["home_win"]
        predicted = row["home_win_probability"]

        p = min(max(predicted, 1e-15), 1 - 1e-15)

        total_log_loss -= (
            actual * math.log(p)
            + (1 - actual) * math.log(1 - p)
        )

        total_brier += (predicted - actual) ** 2

        correct_predictions += int(
            (predicted >= 0.5) == bool(actual)
        )

    return {
        "games": total,
        "log_loss": total_log_loss / total,
        "brier": total_brier / total,
        "accuracy": correct_predictions / total,
    }


# ==========================================
# 3. LOAD HISTORICAL GAMES
# ==========================================

con = duckdb.connect(str(DB_PATH))

try:
    print("\nBuilding historical pregame Elo ratings...")

    print("Source: Corrected regular-season dataset")

    games = con.execute("""
        SELECT
            game_id,

            MIN(season_start_year) AS season,

            MIN(game_date) AS game_date,

            MAX(
                CASE WHEN is_home
                THEN team_id END
            ) AS home_team_id,

            MAX(
                CASE WHEN NOT is_home
                THEN team_id END
            ) AS away_team_id,

            MAX(
                CASE WHEN is_home
                THEN CAST(won AS INTEGER) END
            ) AS home_win,

            MAX(
                CASE WHEN NOT is_home
                THEN CAST(won AS INTEGER) END
            ) AS away_win,

            MAX(
                CASE WHEN is_home
                THEN points END
            ) AS home_points,

            MAX(
                CASE WHEN NOT is_home
                THEN points END
            ) AS away_points,

            COUNT(*) AS team_count,

            COUNT(*) FILTER (
                WHERE is_home = TRUE
            ) AS home_count,

            COUNT(*) FILTER (
                WHERE is_home = FALSE
            ) AS away_count

        FROM regular_season_team_games_corrected

        GROUP BY game_id

        ORDER BY season, game_date, game_id
    """).fetchall()

    print(f"Loaded {len(games):,} games.")


    # ==========================================
    # 4. VALIDATE ALL GAME RESULTS
    # ==========================================

    print("\nValidating historical game results...")

    for game in games:
        (
            game_id,
            season,
            game_date,
            home_id,
            away_id,
            home_win,
            away_win,
            home_points,
            away_points,
            team_count,
            home_count,
            away_count,
        ) = game

        errors = []

        if team_count != 2:
            errors.append("Expected two team records")

        if home_count != 1 or away_count != 1:
            errors.append("Invalid home/away structure")

        if (
            home_id is None
            or away_id is None
            or home_id == away_id
        ):
            errors.append("Invalid team IDs")

        if (
            home_points is None
            or away_points is None
            or home_points == away_points
        ):
            errors.append("Invalid final score")

        if (
            home_win not in (0, 1)
            or away_win not in (0, 1)
            or home_win + away_win != 1
        ):
            errors.append("Invalid win indicators")

        if (
            home_points is not None
            and away_points is not None
            and home_points != away_points
            and home_win != int(
                home_points > away_points
            )
        ):
            errors.append("Winner does not match score")

        if season is None or game_date is None:
            errors.append("Missing season or date")

        if errors:
            raise ValueError(
                f"Game {game_id}: {', '.join(errors)}"
            )

    print("All game results passed validation.")


    # ==========================================
    # 5. BUILD HISTORICAL ELO RATINGS
    # ==========================================

    ratings = {}
    last_active_season = {}
    predictions = []

    for season, season_iterator in groupby(
        games,
        key=lambda game: game[1]
    ):

        season_games = list(season_iterator)

        teams = set()

        for game in season_games:
            teams.add(game[3])
            teams.add(game[4])

        # Regress each returning team's Elo
        # toward the starting rating.
        #
        # Teams without a consecutive prior
        # season begin at STARTING_ELO.

        for team_id in teams:
            previous_season = last_active_season.get(
                team_id
            )

            if previous_season == season - 1:
                ratings[team_id] = (
                    STARTING_ELO
                    + SEASON_RETENTION
                    * (
                        ratings[team_id]
                        - STARTING_ELO
                    )
                )
            else:
                ratings[team_id] = STARTING_ELO

        # Group games by date to ensure that
        # same-day results cannot influence
        # another game's prediction.

        for game_date, date_iterator in groupby(
            season_games,
            key=lambda game: game[2]
        ):

            daily_games = list(date_iterator)
            daily_changes = defaultdict(float)

            for game in daily_games:
                (
                    game_id,
                    _,
                    _,
                    home_id,
                    away_id,
                    home_win,
                    away_win,
                    home_points,
                    away_points,
                    *_,
                ) = game

                home_elo = ratings[home_id]
                away_elo = ratings[away_id]

                predicted_probability = win_probability(
                    home_elo,
                    away_elo
                )

                # Save the PRE-GAME prediction.
                predictions.append({
                    "game_id": game_id,
                    "season_start_year": season,
                    "game_date": game_date,
                    "home_team_id": home_id,
                    "away_team_id": away_id,
                    "home_elo_pre": home_elo,
                    "away_elo_pre": away_elo,
                    "elo_difference_pre": (
                        home_elo - away_elo
                    ),
                    "home_win_probability": (
                        predicted_probability
                    ),
                    "home_win": home_win,
                    "home_points": home_points,
                    "away_points": away_points,
                })

                # Calculate rating changes, but
                # don't apply them until every game
                # on this date has been predicted.

                change = K_FACTOR * (
                    home_win - predicted_probability
                )

                daily_changes[home_id] += change
                daily_changes[away_id] -= change

            for team_id, change in daily_changes.items():
                ratings[team_id] += change

        for team_id in teams:
            last_active_season[team_id] = season

    print("\nElo calculations completed.")


    # ==========================================
    # 6. SAVE RESULTS TO DUCKDB
    # ==========================================

    df = pd.DataFrame(predictions)

    con.register("elo_results_df", df)

    con.execute("""
        CREATE OR REPLACE TABLE
            elo_game_predictions AS
        SELECT *
        FROM elo_results_df
    """)

    duplicates = con.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT game_id
            FROM elo_game_predictions
            GROUP BY game_id
            HAVING COUNT(*) > 1
        )
    """).fetchone()[0]

    print("\n=== ELO DATASET VALIDATION ===")
    print(f"Total games: {len(df):,}")
    print(f"Seasons: {df['season_start_year'].nunique()}")
    print(f"Duplicate games: {duplicates:,}")

    if duplicates != 0 or len(df) != len(games):
        raise ValueError(
            "Elo output validation failed."
        )


    # ==========================================
    # 7. EVALUATE DEVELOPMENT SEASONS
    # ==========================================

    development_rows = [
        row for row in predictions
        if DEVELOPMENT_START
        <= row["season_start_year"]
        <= DEVELOPMENT_END
    ]

    print("\n=== HISTORICAL ELO PERFORMANCE ===")

    metrics = calculate_metrics(development_rows)

    if metrics:
        print(
            f"Games evaluated: "
            f"{metrics['games']:,}"
        )
        print(
            f"Log loss: "
            f"{metrics['log_loss']:.4f}"
        )
        print(
            f"Brier score: "
            f"{metrics['brier']:.4f}"
        )
        print(
            f"Accuracy: "
            f"{metrics['accuracy']:.2%}"
        )

    print("\n=== PERFORMANCE BY SEASON ===")

    for season in range(
        DEVELOPMENT_START,
        DEVELOPMENT_END + 1
    ):

        season_rows = [
            row for row in development_rows
            if row["season_start_year"] == season
        ]

        result = calculate_metrics(season_rows)

        if result:
            print(
                f"{season}: "
                f"{result['games']:,} games | "
                f"Log loss: "
                f"{result['log_loss']:.4f} | "
                f"Brier: "
                f"{result['brier']:.4f} | "
                f"Accuracy: "
                f"{result['accuracy']:.2%}"
            )


    # ==========================================
    # 8. FINAL SUMMARY
    # ==========================================

    print("\n=== ELO PARAMETERS ===")
    print(f"Starting Elo: {STARTING_ELO}")
    print(f"K-factor: {K_FACTOR}")
    print(f"Home advantage: {HOME_ADVANTAGE}")
    print(f"Season retention: {SEASON_RETENTION}")

    print(
        f"\n{FINAL_TEST_SEASON}-"
        f"{FINAL_TEST_SEASON + 1} "
        "reserved for final evaluation."
    )

    print(
        "\nHistorical pregame Elo "
        "table created successfully!"
    )

finally:
    con.close()
