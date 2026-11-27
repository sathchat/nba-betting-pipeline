
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "nba.duckdb"

con = duckdb.connect(str(DB_PATH))

try:
    print("Creating clean NBA analytical tables...")

    con.execute("""
        CREATE OR REPLACE TABLE analytics_team_games AS
        SELECT
            t.gameId AS game_id,
            TRY_CAST(t.gameDate AS DATE) AS game_date,
            TRY_CAST(t.teamId AS BIGINT) AS team_id,
            t.teamName AS team_name,
            TRY_CAST(t.opponentTeamId AS BIGINT) AS opponent_id,

            CASE
                WHEN LOWER(TRIM(t.home)) IN ('true', '1')
                    THEN TRUE
                WHEN LOWER(TRIM(t.home)) IN ('false', '0')
                    THEN FALSE
                ELSE NULL
            END AS is_home,

            CASE
                WHEN LOWER(TRIM(t.win)) IN ('true', '1')
                    THEN TRUE
                WHEN LOWER(TRIM(t.win)) IN ('false', '0')
                    THEN FALSE
                ELSE NULL
            END AS won,

            TRY_CAST(t.teamScore AS INTEGER) AS points,
            TRY_CAST(t.opponentScore AS INTEGER) AS opponent_points,

            TRY_CAST(t.fieldGoalsAttempted AS INTEGER) AS fga,
            TRY_CAST(t.fieldGoalsMade AS INTEGER) AS fgm,
            TRY_CAST(t.threePointersAttempted AS INTEGER) AS fg3a,
            TRY_CAST(t.threePointersMade AS INTEGER) AS fg3m,
            TRY_CAST(t.freeThrowsAttempted AS INTEGER) AS fta,
            TRY_CAST(t.freeThrowsMade AS INTEGER) AS ftm,

            TRY_CAST(t.reboundsTotal AS INTEGER) AS rebounds,
            TRY_CAST(t.assists AS INTEGER) AS assists,
            TRY_CAST(t.turnovers AS INTEGER) AS turnovers,
            TRY_CAST(t.steals AS INTEGER) AS steals,
            TRY_CAST(t.blocks AS INTEGER) AS blocks,

            COALESCE(g.gameType, t.gameType) AS game_type

        FROM team_statistics t

        LEFT JOIN games g
            ON t.gameId = g.gameId

        WHERE t.teamId IS NOT NULL
          AND TRIM(t.teamId) <> ''
          AND t.teamId <> '0'
    """)

    # Count total records
    count = con.execute("""
        SELECT COUNT(*)
        FROM analytics_team_games
    """).fetchone()[0]

    # Count unique games
    unique_games = con.execute("""
        SELECT COUNT(DISTINCT game_id)
        FROM analytics_team_games
    """).fetchone()[0]

    # Check invalid or missing dates
    invalid_dates = con.execute("""
        SELECT COUNT(*)
        FROM analytics_team_games
        WHERE game_date IS NULL
    """).fetchone()[0]

    # Check duplicate team-game combinations
    duplicate_keys = con.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT game_id, team_id
            FROM analytics_team_games
            GROUP BY game_id, team_id
            HAVING COUNT(*) > 1
        )
    """).fetchone()[0]

    # Check missing game classifications
    missing_types = con.execute("""
        SELECT COUNT(*)
        FROM analytics_team_games
        WHERE game_type IS NULL
    """).fetchone()[0]

    print("\n=== ANALYTICS TABLE SUMMARY ===")
    print(f"Team-game records: {count:,}")
    print(f"Unique games: {unique_games:,}")
    print(f"Invalid or missing game dates: {invalid_dates:,}")
    print(f"Duplicate team-game keys: {duplicate_keys:,}")
    print(f"Missing game classifications: {missing_types:,}")

    # Display sample records
    print("\n=== SAMPLE RECORDS ===")

    sample = con.execute("""
        SELECT
            game_date,
            team_name,
            points,
            opponent_points,
            won,
            game_type
        FROM analytics_team_games
        WHERE game_date IS NOT NULL
        ORDER BY game_date DESC
        LIMIT 5
    """).df()

    print(sample.to_string(index=False))

    print("\nAnalytics table created successfully!")

finally:
    con.close()
