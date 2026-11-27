
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "nba.duckdb"

con = duckdb.connect(str(DB_PATH), read_only=True)

try:
    print("\n=== PLAYER COVERAGE DIAGNOSIS ===")

    # One row per eligible game, to prevent duplication
    # when joining to player_statistics.
    con.execute("""
        CREATE TEMP VIEW eligible_games AS
        SELECT DISTINCT
            game_id,
            season_start_year
        FROM regular_season_team_games_corrected
    """)

    con.execute("""
        CREATE TEMP VIEW eligible_players AS
        SELECT
            g.season_start_year,
            p.gameId AS game_id,
            p.personId AS player_id,
            p.playerteamId AS raw_team_id,
            p.playerteamName AS team_name,
            p.playerteamCity AS team_city,
            p.numMinutes AS raw_minutes,
            TRY_CAST(p.numMinutes AS DOUBLE)
                AS numeric_minutes,
            p.comment,
            p.startingPosition
                AS starting_position
        FROM player_statistics p
        JOIN eligible_games g
          ON p.gameId = g.game_id
    """)

    # ==========================================
    # 1. MISSING IDENTIFIERS BY SEASON
    # ==========================================

    print("\n1. TEAM-ID COVERAGE BY SEASON")

    rows = con.execute("""
        SELECT
            season_start_year,
            COUNT(*) AS records,
            COUNT(*) FILTER (
                WHERE raw_team_id IS NULL
                   OR TRIM(raw_team_id) = ''
            ) AS missing_team_id,
            COUNT(*) FILTER (
                WHERE numeric_minutes > 0
            ) AS positive_minutes,
            COUNT(*) FILTER (
                WHERE numeric_minutes > 0
                  AND (
                      raw_team_id IS NULL
                      OR TRIM(raw_team_id) = ''
                  )
            ) AS playing_without_team_id
        FROM eligible_players
        GROUP BY 1
        ORDER BY playing_without_team_id DESC
        LIMIT 20
    """).fetchall()

    print(
        "Season | Records | Missing team ID | "
        "Positive minutes | Playing without team ID"
    )

    for row in rows:
        print(row)

    # ==========================================
    # 2. PROBLEM SEASON SAMPLES
    # ==========================================

    print("\n2. PLAYER RECORDS FROM PROBLEM SEASONS")

    for season in [2021, 2000, 2024]:
        rows = con.execute("""
            SELECT
                game_id,
                player_id,
                raw_team_id,
                team_city,
                team_name,
                raw_minutes,
                comment
            FROM eligible_players
            WHERE season_start_year = ?
            ORDER BY game_id, player_id
            LIMIT 15
        """, [season]).fetchall()

        print(f"\nSeason {season}:")

        for row in rows:
            print(row)

    # ==========================================
    # 3. CAN WE MATCH NAMES TO TEAM IDS?
    # ==========================================

    print("\n3. MISSING TEAM-ID NAME MATCHES")

    matches = con.execute("""
        WITH candidates AS (
            SELECT
                p.*,
                g.team_id,
                g.team_name AS matched_team_name
            FROM eligible_players p
            JOIN regular_season_team_games_corrected g
              ON p.game_id = g.game_id
             AND LOWER(TRIM(p.team_name))
                 = LOWER(TRIM(g.team_name))
            WHERE p.raw_team_id IS NULL
               OR TRIM(p.raw_team_id) = ''
        )
        SELECT
            season_start_year,
            COUNT(*) AS matching_rows,
            COUNT(DISTINCT game_id) AS matching_games
        FROM candidates
        GROUP BY 1
        ORDER BY matching_rows DESC
        LIMIT 20
    """).fetchall()

    for row in matches:
        print(row)

    # Check whether a player with a missing team ID
    # can be assigned to exactly one team by name.
    print("\n4. AMBIGUOUS NAME MATCHES")

    ambiguous = con.execute("""
        WITH candidates AS (
            SELECT
                p.game_id,
                p.player_id,
                COUNT(DISTINCT g.team_id) AS team_matches
            FROM eligible_players p
            JOIN regular_season_team_games_corrected g
              ON p.game_id = g.game_id
             AND LOWER(TRIM(p.team_name))
                 = LOWER(TRIM(g.team_name))
            WHERE p.raw_team_id IS NULL
               OR TRIM(p.raw_team_id) = ''
            GROUP BY p.game_id, p.player_id
        )
        SELECT
            COUNT(*) FILTER (WHERE team_matches = 1),
            COUNT(*) FILTER (WHERE team_matches > 1)
        FROM candidates
    """).fetchone()

    print("Unique player-team matches:", ambiguous[0])
    print("Ambiguous player-team matches:", ambiguous[1])

    # ==========================================
    # 5. MINUTES FORMAT DIAGNOSIS
    # ==========================================

    print("\n5. SUSPICIOUS MINUTE VALUES")

    rows = con.execute("""
        SELECT
            season_start_year,
            game_id,
            player_id,
            raw_minutes,
            team_name
        FROM eligible_players
        WHERE numeric_minutes > 60
           OR (
               numeric_minutes IS NOT NULL
               AND ROUND(
                   (
                       numeric_minutes
                       - FLOOR(numeric_minutes)
                   ) * 100
               ) >= 60
           )
        ORDER BY season_start_year DESC, game_id
        LIMIT 30
    """).fetchall()

    for row in rows:
        print(row)

    print("\n6. MINUTES FORMAT COUNTS")

    rows = con.execute("""
        SELECT
            season_start_year,
            COUNT(*) FILTER (
                WHERE numeric_minutes IS NOT NULL
            ) AS numeric_minutes_rows,
            COUNT(*) FILTER (
                WHERE numeric_minutes > 60
            ) AS over_60_minutes,
            COUNT(*) FILTER (
                WHERE numeric_minutes IS NOT NULL
                  AND ROUND(
                      (
                          numeric_minutes
                          - FLOOR(numeric_minutes)
                      ) * 100
                  ) >= 60
            ) AS fractional_over_59
        FROM eligible_players
        GROUP BY 1
        HAVING over_60_minutes > 0
            OR fractional_over_59 > 0
        ORDER BY 1 DESC
    """).fetchall()

    for row in rows:
        print(row)

    print("\nDiagnosis complete!")

finally:
    con.close()
