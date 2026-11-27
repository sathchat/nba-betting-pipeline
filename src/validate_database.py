
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "nba.duckdb"

con = duckdb.connect(str(DB_PATH), read_only=True)

try:
    print("\n=== DATABASE VALIDATION ===")

    # 1. Verify team record counts
    print("\n1. TEAMS PER GAME")

    rows = con.execute("""
        SELECT team_count, COUNT(*) AS game_count
        FROM (
            SELECT gameId, COUNT(*) AS team_count
            FROM team_statistics
            GROUP BY gameId
        )
        GROUP BY team_count
        ORDER BY team_count
    """).fetchall()

    for team_count, game_count in rows:
        print(f"{team_count} team records: {game_count:,} games")

    # 2. Investigate games with unexpected team counts
    print("\n2. GAMES WITH UNEXPECTED TEAM RECORDS")

    rows = con.execute("""
        SELECT
            t.gameId,
            t.gameDate,
            t.teamId,
            t.teamName,
            t.opponentTeamName,
            t.teamScore
        FROM team_statistics t
        WHERE t.gameId IN (
            SELECT gameId
            FROM team_statistics
            GROUP BY gameId
            HAVING COUNT(*) <> 2
        )
        ORDER BY t.gameId, t.teamId
    """).fetchall()

    if not rows:
        print("All games have exactly two team records.")
    else:
        for row in rows:
            print(row)

    # 3. Check relationships
    print("\n3. RELATIONSHIP VALIDATION")

    queries = {
        "Team records without a game": """
            SELECT COUNT(*)
            FROM team_statistics t
            WHERE NOT EXISTS (
                SELECT 1 FROM games g
                WHERE g.gameId = t.gameId
            )
        """,
        "Games without team statistics": """
            SELECT COUNT(*)
            FROM games g
            WHERE NOT EXISTS (
                SELECT 1 FROM team_statistics t
                WHERE t.gameId = g.gameId
            )
        """,
        "Player records without a game": """
            SELECT COUNT(*)
            FROM player_statistics p
            WHERE NOT EXISTS (
                SELECT 1 FROM games g
                WHERE g.gameId = p.gameId
            )
        """,
        "Player records without a matching team-game": """
            SELECT COUNT(*)
            FROM player_statistics p
            WHERE NOT EXISTS (
                SELECT 1 FROM team_statistics t
                WHERE t.gameId = p.gameId
                  AND t.teamId = p.playerteamId
            )
        """,
    }

    for label, sql in queries.items():
        count = con.execute(sql).fetchone()[0]
        print(f"{label}: {count:,}")

    # 4. Count distinct missing games in player data
    print("\n4. UNMATCHED PLAYER GAMES")

    row = con.execute("""
        SELECT
            COUNT(*) AS player_records,
            COUNT(DISTINCT p.gameId) AS unique_games
        FROM player_statistics p
        WHERE NOT EXISTS (
            SELECT 1 FROM games g
            WHERE g.gameId = p.gameId
        )
    """).fetchone()

    print(f"Unmatched player records: {row[0]:,}")
    print(f"Distinct unmatched game IDs: {row[1]:,}")

    # 5. Show examples of unmatched games
    print("\n5. EXAMPLES OF UNMATCHED PLAYER GAMES")

    rows = con.execute("""
        SELECT
            p.gameId,
            MIN(p.gameDate) AS game_date,
            MIN(p.gameType) AS game_type,
            COUNT(*) AS player_records
        FROM player_statistics p
        WHERE NOT EXISTS (
            SELECT 1 FROM games g
            WHERE g.gameId = p.gameId
        )
        GROUP BY p.gameId
        ORDER BY player_records DESC, p.gameId
        LIMIT 15
    """).fetchall()

    for row in rows:
        print(row)

    # 6. Investigate the historical distribution
    print("\n6. UNMATCHED PLAYER RECORDS BY YEAR")

    rows = con.execute("""
        SELECT
            LEFT(p.gameDate, 4) AS year,
            COUNT(*) AS records,
            COUNT(DISTINCT p.gameId) AS games
        FROM player_statistics p
        WHERE NOT EXISTS (
            SELECT 1 FROM games g
            WHERE g.gameId = p.gameId
        )
        GROUP BY 1
        ORDER BY 1
    """).fetchall()

    for year, records, games in rows:
        print(f"{year}: {records:,} records, {games:,} games")

    # 7. Missing identifiers
    print("\n7. MISSING IDENTIFIERS")

    checks = {
        "games": ["gameId"],
        "team_statistics": ["gameId", "teamId"],
        "player_statistics": [
            "gameId",
            "playerteamId",
            "personId"
        ],
    }

    for table, columns in checks.items():
        for col in columns:
            missing = con.execute(f"""
                SELECT COUNT(*)
                FROM {table}
                WHERE {col} IS NULL
                   OR TRIM({col}) = ''
            """).fetchone()[0]

            print(f"{table}.{col}: {missing:,}")

    print("\nValidation complete!")

finally:
    con.close()
