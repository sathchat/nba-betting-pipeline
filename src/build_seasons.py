
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "nba.duckdb"

con = duckdb.connect(str(DB_PATH))

try:
    print("\nBuilding season-aware NBA tables...")

    # ==========================================
    # 1. ADD NBA SEASON IDENTIFIERS
    # ==========================================

    con.execute("""
        CREATE OR REPLACE TABLE season_team_games AS

        WITH parsed AS (
            SELECT
                *,
                LEFT(game_id, 1) AS game_id_prefix,
                TRY_CAST(
                    SUBSTR(game_id, 2, 2) AS INTEGER
                ) AS season_code
            FROM analytics_team_games
        ),

        labeled AS (
            SELECT
                *,
                CASE
                    WHEN season_code BETWEEN 46 AND 99
                        THEN 1900 + season_code
                    WHEN season_code BETWEEN 0 AND 45
                        THEN 2000 + season_code
                    ELSE NULL
                END AS season_start_year
            FROM parsed
        )

        SELECT
            *,

            CASE
                WHEN game_id_prefix = '2'
                 AND game_type IN (
                    'Regular Season',
                    'NBA Emirates Cup'
                 )
                THEN TRUE
                ELSE FALSE
            END AS is_regular_season

        FROM labeled
    """)

    # ==========================================
    # 2. VALIDATE SEASON IDENTIFIERS
    # ==========================================

    print("\n=== SEASON IDENTIFIER VALIDATION ===")

    invalid_ids = con.execute("""
        SELECT COUNT(*)
        FROM season_team_games
        WHERE NOT regexp_full_match(
            game_id, '[0-9]{8}'
        )
        OR season_start_year IS NULL
    """).fetchone()[0]

    invalid_dates = con.execute("""
        SELECT COUNT(*)
        FROM season_team_games
        WHERE game_date IS NULL
           OR YEAR(game_date) NOT BETWEEN
              season_start_year AND season_start_year + 1
    """).fetchone()[0]

    print(f"Invalid game IDs: {invalid_ids:,}")
    print(f"Season/date mismatches: {invalid_dates:,}")

    if invalid_ids or invalid_dates:
        raise ValueError(
            "Invalid season identifiers found."
        )

    # ==========================================
    # 3. AUDIT GAME CLASSIFICATIONS
    # ==========================================

    print("\n=== GAME TYPES BY ID PREFIX ===")

    rows = con.execute("""
        SELECT
            game_id_prefix,
            game_type,
            COUNT(DISTINCT game_id) AS games
        FROM season_team_games
        GROUP BY 1, 2
        ORDER BY 1, 2
    """).fetchall()

    for row in rows:
        print(row)

    # Identify any regular-season classifications
    # that have a non-regular-season ID prefix.

    print("\n=== CLASSIFICATION ANOMALIES ===")

    anomalies = con.execute("""
        SELECT DISTINCT
            game_id,
            game_date,
            game_type,
            game_id_prefix,
            season_start_year
        FROM season_team_games
        WHERE game_type IN (
            'Regular Season',
            'NBA Emirates Cup'
        )
        AND game_id_prefix <> '2'
        ORDER BY game_date, game_id
    """).fetchall()

    if anomalies:
        for row in anomalies:
            print(row)
    else:
        print("No classification anomalies found.")

    # Only the known prefix-6 classification
    # inconsistency is permitted at this stage.
    # Other discrepancies require investigation.

    unexpected_anomalies = [
        row for row in anomalies
        if not (
            row[3] == '6'
            and row[2] == 'Regular Season'
        )
    ]

    if unexpected_anomalies:
        raise ValueError(
            "Unexpected classification anomalies found."
        )

    # Check whether regular-season ID prefixes
    # have classifications we did not anticipate.

    unexpected_regular_ids = con.execute("""
        SELECT COUNT(DISTINCT game_id)
        FROM season_team_games
        WHERE game_id_prefix = '2'
          AND (
              game_type IS NULL
              OR game_type NOT IN (
                  'Regular Season',
                  'NBA Emirates Cup'
              )
          )
    """).fetchone()[0]

    print(
        "Prefix-2 games with unexpected types: "
        f"{unexpected_regular_ids:,}"
    )

    if unexpected_regular_ids:
        raise ValueError(
            "Some prefix-2 games need classification review."
        )

    # ==========================================
    # 4. BUILD REGULAR-SEASON TABLE
    # ==========================================

    con.execute("""
        CREATE OR REPLACE TABLE
            regular_season_team_games AS

        SELECT
            * EXCLUDE (
                season_code,
                game_id_prefix,
                is_regular_season
            )
        FROM season_team_games
        WHERE is_regular_season = TRUE
    """)

    # ==========================================
    # 5. VALIDATE OUTPUT
    # ==========================================

    print("\n=== REGULAR-SEASON SUMMARY ===")

    summary = con.execute("""
        SELECT
            COUNT(*) AS team_games,
            COUNT(DISTINCT game_id) AS games,
            COUNT(DISTINCT season_start_year) AS seasons,
            MIN(season_start_year) AS earliest,
            MAX(season_start_year) AS latest
        FROM regular_season_team_games
    """).fetchone()

    print(f"Team-game records: {summary[0]:,}")
    print(f"Unique games: {summary[1]:,}")
    print(f"Seasons represented: {summary[2]:,}")
    print(f"Earliest season: {summary[3]}")
    print(f"Latest season: {summary[4]}")

    duplicates = con.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT game_id, team_id
            FROM regular_season_team_games
            GROUP BY game_id, team_id
            HAVING COUNT(*) > 1
        )
    """).fetchone()[0]

    invalid_team_counts = con.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT game_id
            FROM regular_season_team_games
            GROUP BY game_id
            HAVING COUNT(*) <> 2
        )
    """).fetchone()[0]

    print(f"Duplicate team-game keys: {duplicates:,}")
    print(
        "Games without exactly two teams: "
        f"{invalid_team_counts:,}"
    )

    if duplicates or invalid_team_counts:
        raise ValueError(
            "Regular-season integrity checks failed."
        )

    # ==========================================
    # 6. CHECK HISTORICAL SEASON BOUNDARIES
    # ==========================================

    print("\n=== HISTORICAL SEASON EXAMPLES ===")

    rows = con.execute("""
        SELECT
            season_start_year,
            MIN(game_date) AS first_game,
            MAX(game_date) AS last_game,
            COUNT(DISTINCT game_id) AS games
        FROM regular_season_team_games
        WHERE season_start_year IN (
            1998, 2011, 2019, 2020, 2023, 2025
        )
        GROUP BY 1
        ORDER BY 1
    """).fetchall()

    for row in rows:
        print(row)

    print("\nSeason-aware tables created successfully!")

finally:
    con.close()
