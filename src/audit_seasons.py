
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "nba.duckdb"

con = duckdb.connect(str(DB_PATH), read_only=True)

try:
    print("\n=== HISTORICAL NBA SEASON AUDIT ===")

    # Examine how game IDs correspond to NBA seasons.
    print("\n1. GAME ID PREFIXES IN UNUSUAL SEASONS")

    periods = [
        ("1998-2000", "1998-07-01", "2000-06-30"),
        ("2011-2013", "2011-07-01", "2013-06-30"),
        ("2019-2021", "2019-07-01", "2021-09-30"),
        ("2023-2024", "2023-07-01", "2024-06-30"),
        ("2025-2026", "2025-07-01", "2026-10-18")
    ]

    for label, start, end in periods:
        print(f"\nPeriod: {label}")

        rows = con.execute("""
            SELECT
                LEFT(game_id, 3) AS id_prefix,
                MIN(game_date) AS first_game,
                MAX(game_date) AS last_game,
                COUNT(DISTINCT game_id) AS games
            FROM analytics_team_games
            WHERE game_date BETWEEN ? AND ?
            GROUP BY 1
            ORDER BY first_game, id_prefix
        """, [start, end]).fetchall()

        for row in rows:
            print(row)

    # Inspect NBA Cup classifications.
    print("\n2. NBA CUP CLASSIFICATIONS")

    rows = con.execute("""
        SELECT
            game_type,
            MIN(game_date) AS first_game,
            MAX(game_date) AS last_game,
            COUNT(DISTINCT game_id) AS games
        FROM analytics_team_games
        WHERE LOWER(game_type) LIKE '%cup%'
        GROUP BY game_type
        ORDER BY game_type
    """).fetchall()

    for row in rows:
        print(row)

    # Examine examples of Cup game IDs.
    print("\n3. SAMPLE NBA CUP GAMES")

    rows = con.execute("""
        SELECT DISTINCT
            game_id,
            game_date,
            game_type
        FROM analytics_team_games
        WHERE LOWER(game_type) LIKE '%cup%'
        ORDER BY game_date DESC, game_id
        LIMIT 20
    """).fetchall()

    for row in rows:
        print(row)

    # Check historical regular-season coverage.
    print("\n4. REGULAR-SEASON COVERAGE BY DECADE")

    rows = con.execute("""
        SELECT
            (YEAR(game_date) // 10) * 10 AS decade,
            COUNT(DISTINCT game_id) AS games,
            COUNT(DISTINCT team_id) AS team_ids
        FROM analytics_team_games
        WHERE game_type = 'Regular Season'
        GROUP BY 1
        ORDER BY 1
    """).fetchall()

    for row in rows:
        print(row)

    print("\nSeason audit complete!")

finally:
    con.close()
