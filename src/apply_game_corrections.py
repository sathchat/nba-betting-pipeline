
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "nba.duckdb"

# Format:
# game_id, home_score, away_score, source_url
CORRECTIONS = [
    (
        "20400090", 105, 102,
        "https://www.basketball-reference.com/boxscores/200411130POR.html"
    ),
    (
        "21000028", 90, 91,
        "https://www.basketball-reference.com/boxscores/201010290DAL.html"
    ),
    (
        "22400627", 128, 112,
        "https://www.nba.com/game/was-vs-uta-0022400627"
    ),
    (
        "22400988", 105, 116,
        "https://www.nba.com/game/ORL-vs-SAS-0022400988/boxscore"
    ),
]

con = duckdb.connect(str(DB_PATH))

try:
    print("\nApplying verified NBA game corrections...")

    con.execute("BEGIN TRANSACTION")

    # Store corrections separately from original data.
    con.execute("""
        CREATE OR REPLACE TABLE game_score_corrections (
            game_id VARCHAR PRIMARY KEY,
            home_points INTEGER NOT NULL,
            away_points INTEGER NOT NULL,
            source_url VARCHAR NOT NULL
        )
    """)

    con.executemany("""
        INSERT INTO game_score_corrections
        VALUES (?, ?, ?, ?)
    """, CORRECTIONS)

    # Verify each game exists before applying corrections.
    matched = con.execute("""
        SELECT COUNT(DISTINCT t.game_id)
        FROM regular_season_team_games t
        INNER JOIN game_score_corrections c
            ON t.game_id = c.game_id
    """).fetchone()[0]

    if matched != len(CORRECTIONS):
        raise ValueError(
            "Not all correction game IDs exist in the dataset."
        )

    # Create a corrected copy.
    # Both teams' scores, opponent scores, and win
    # indicators are updated consistently.
    con.execute("""
        CREATE OR REPLACE TABLE
            regular_season_team_games_corrected AS

        SELECT
            t.* EXCLUDE (
                points,
                opponent_points,
                won
            ),

            CASE
                WHEN c.game_id IS NULL THEN t.points
                WHEN t.is_home THEN c.home_points
                ELSE c.away_points
            END AS points,

            CASE
                WHEN c.game_id IS NULL THEN t.opponent_points
                WHEN t.is_home THEN c.away_points
                ELSE c.home_points
            END AS opponent_points,

            CASE
                WHEN c.game_id IS NULL THEN t.won
                WHEN t.is_home
                    THEN c.home_points > c.away_points
                ELSE c.away_points > c.home_points
            END AS won,

            c.game_id IS NOT NULL AS is_score_corrected,

            -- Only final scores and outcomes were verified.
            -- Other box-score statistics may need repair.
            c.game_id IS NOT NULL AS requires_boxscore_review

        FROM regular_season_team_games t
        LEFT JOIN game_score_corrections c
            ON t.game_id = c.game_id
    """)

    print("\n=== CORRECTED GAMES ===")

    rows = con.execute("""
        SELECT
            t.game_id,
            t.game_date,
            t.team_name,
            t.is_home,
            t.points,
            t.opponent_points,
            t.won
        FROM regular_season_team_games_corrected t
        WHERE t.is_score_corrected
        ORDER BY t.game_id, t.is_home DESC
    """).fetchall()

    for row in rows:
        print(row)

    # Validate every game after correction.
    invalid = con.execute("""
        WITH game_results AS (
            SELECT
                game_id,
                COUNT(*) AS team_count,

                MAX(
                    CASE WHEN is_home THEN points END
                ) AS home_points,

                MAX(
                    CASE WHEN NOT is_home THEN points END
                ) AS away_points,

                MAX(
                    CASE WHEN is_home
                    THEN opponent_points END
                ) AS home_opponent_points,

                MAX(
                    CASE WHEN NOT is_home
                    THEN opponent_points END
                ) AS away_opponent_points,

                MAX(
                    CASE WHEN is_home
                    THEN CAST(won AS INTEGER) END
                ) AS home_win,

                MAX(
                    CASE WHEN NOT is_home
                    THEN CAST(won AS INTEGER) END
                ) AS away_win

            FROM regular_season_team_games_corrected
            GROUP BY game_id
        )
        SELECT COUNT(*)
        FROM game_results
        WHERE team_count <> 2
           OR home_points IS NULL
           OR away_points IS NULL
           OR home_points = away_points
           OR home_points IS DISTINCT FROM
                away_opponent_points
           OR away_points IS DISTINCT FROM
                home_opponent_points
           OR home_win IS DISTINCT FROM
                CASE WHEN home_points > away_points
                     THEN 1 ELSE 0 END
           OR away_win IS DISTINCT FROM
                CASE WHEN away_points > home_points
                     THEN 1 ELSE 0 END
    """).fetchone()[0]

    summary = con.execute("""
        SELECT
            COUNT(*) AS team_rows,
            COUNT(DISTINCT game_id) AS games,
            COUNT(*) FILTER (
                WHERE is_score_corrected
            ) AS corrected_team_rows
        FROM regular_season_team_games_corrected
    """).fetchone()

    print("\n=== FINAL VALIDATION ===")
    print(f"Team-game records: {summary[0]:,}")
    print(f"Unique games: {summary[1]:,}")
    print(f"Corrected team records: {summary[2]:,}")
    print(f"Games failing score checks: {invalid:,}")

    if summary[1] != 66833 or invalid != 0:
        raise ValueError(
            "Corrected dataset failed validation."
        )

    con.execute("COMMIT")
    print("\nCorrections saved successfully!")

except Exception:
    con.execute("ROLLBACK")
    raise

finally:
    con.close()
