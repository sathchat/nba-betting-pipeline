
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "nba.duckdb"

con = duckdb.connect(str(DB_PATH), read_only=True)

try:
    print("\n=== PLAYER ROTATION DATA AUDIT ===")

    # Restrict to games in our regular-season dataset.
    con.execute("""
        CREATE TEMP VIEW player_rotation_audit AS
        SELECT
            g.game_id,
            g.season_start_year,
            g.team_id,
            p.personId AS player_id,
            p.playerteamId AS player_team_id,
            p.numMinutes AS raw_minutes,
            TRY_CAST(p.numMinutes AS DOUBLE)
                AS numeric_minutes,
            TRY_CAST(p.points AS DOUBLE) AS points,
            TRY_CAST(p.assists AS DOUBLE) AS assists,
            TRY_CAST(p.reboundsTotal AS DOUBLE) AS rebounds,
            TRY_CAST(p.turnovers AS DOUBLE) AS turnovers
        FROM regular_season_team_games_corrected g
        LEFT JOIN player_statistics p
            ON g.game_id = p.gameId
            AND TRY_CAST(p.playerteamId AS BIGINT)
                = g.team_id
    """)

    print("\n1. PLAYER ROW QUALITY")

    result = con.execute("""
        SELECT
            COUNT(*) FILTER (
                WHERE player_id IS NOT NULL
            ) AS player_rows,
            COUNT(*) FILTER (
                WHERE player_id IS NOT NULL
                  AND numeric_minutes IS NULL
            ) AS missing_minutes,
            COUNT(*) FILTER (
                WHERE numeric_minutes > 0
            ) AS positive_minutes,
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
            ) AS fractional_part_over_59
        FROM player_rotation_audit
    """).fetchone()

    labels = [
        "Matched player records",
        "Player records without valid minutes",
        "Records with positive minutes",
        "Records above 60 numeric minutes",
        "Fractional minute portions >= 60",
    ]

    for label, value in zip(labels, result):
        print(f"{label}: {value:,}")

    print("\n2. TEAM-GAMES WITH FEWER THAN FIVE PLAYERS")

    coverage = con.execute("""
        WITH per_team AS (
            SELECT
                game_id,
                season_start_year,
                team_id,
                COUNT(DISTINCT player_id) FILTER (
                    WHERE numeric_minutes > 0
                ) AS players_with_minutes
            FROM player_rotation_audit
            GROUP BY 1, 2, 3
        )
        SELECT
            season_start_year,
            COUNT(*) AS team_games,
            COUNT(*) FILTER (
                WHERE players_with_minutes < 5
            ) AS insufficient_rotations,
            MIN(players_with_minutes) AS minimum_players
        FROM per_team
        GROUP BY 1
        ORDER BY 1 DESC
    """).fetchall()

    print(
        "Season | Team-games | "
        "Fewer than 5 | Minimum players"
    )

    for season, total, insufficient, minimum in coverage:
        print(
            f"{season}: {total:,} | "
            f"{insufficient:,} | {minimum}"
        )

    print("\n3. DUPLICATE PLAYER-GAME RECORDS")

    duplicate_groups = con.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT game_id, team_id, player_id
            FROM player_rotation_audit
            WHERE player_id IS NOT NULL
            GROUP BY 1, 2, 3
            HAVING COUNT(*) > 1
        )
    """).fetchone()[0]

    print(f"Duplicate groups: {duplicate_groups:,}")

    print("\n4. MISSING OR UNMATCHED PLAYER TEAM IDS")

    result = con.execute("""
        WITH eligible_games AS (
            SELECT DISTINCT game_id
            FROM regular_season_team_games_corrected
        )
        SELECT
            COUNT(*) AS records,
            COUNT(*) FILTER (
                WHERE p.playerteamId IS NULL
                   OR TRIM(p.playerteamId) = ''
            ) AS missing_team_ids,
            COUNT(*) FILTER (
                WHERE p.playerteamId IS NOT NULL
                  AND TRIM(p.playerteamId) <> ''
                  AND NOT EXISTS (
                      SELECT 1
                      FROM regular_season_team_games_corrected g
                      WHERE g.game_id = p.gameId
                        AND TRY_CAST(
                            p.playerteamId AS BIGINT
                        ) = g.team_id
                  )
            ) AS unmatched_team_ids
        FROM player_statistics p
        JOIN eligible_games e
            ON p.gameId = e.game_id
    """).fetchone()

    print(f"Player records in eligible games: {result[0]:,}")
    print(f"Missing team IDs: {result[1]:,}")
    print(f"Unmatched nonmissing team IDs: {result[2]:,}")

    print("\n5. GAMES MISSING PLAYER COVERAGE")

    missing_games = con.execute("""
        SELECT
            game_id,
            season_start_year
        FROM (
            SELECT
                game_id,
                season_start_year,
                COUNT(DISTINCT player_id)
                    AS player_count
            FROM player_rotation_audit
            GROUP BY 1, 2
        )
        WHERE player_count = 0
        ORDER BY season_start_year DESC, game_id
        LIMIT 25
    """).fetchall()

    for row in missing_games:
        print(row)

    print("\n6. SAMPLE TOP FIVE BY REPORTED MINUTES")

    sample = con.execute("""
        WITH ranked AS (
            SELECT
                game_id,
                team_id,
                player_id,
                raw_minutes,
                numeric_minutes,
                points,
                assists,
                rebounds,
                ROW_NUMBER() OVER (
                    PARTITION BY game_id, team_id
                    ORDER BY numeric_minutes DESC NULLS LAST,
                             player_id
                ) AS player_rank
            FROM player_rotation_audit
            WHERE game_id = '22500001'
              AND player_id IS NOT NULL
              AND numeric_minutes > 0
        )
        SELECT *
        FROM ranked
        WHERE player_rank <= 5
        ORDER BY team_id, player_rank
    """).fetchall()

    for row in sample:
        print(row)

    print("\nPlayer rotation audit complete!")

finally:
    con.close()
