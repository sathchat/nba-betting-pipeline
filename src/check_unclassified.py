
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "nba.duckdb"

con = duckdb.connect(str(DB_PATH), read_only=True)

try:
    print("\n=== UNCLASSIFIED GAMES BY YEAR ===")

    rows = con.execute("""
        SELECT
            YEAR(game_date) AS year,
            COUNT(DISTINCT game_id) AS games
        FROM analytics_team_games
        WHERE game_type IS NULL
        GROUP BY 1
        ORDER BY 1
    """).fetchall()

    for year, games in rows:
        print(f"{year}: {games:,} games")

    print("\n=== SAMPLE UNCLASSIFIED GAMES ===")

    rows = con.execute("""
        SELECT
            game_id,
            game_date,
            team_name,
            points,
            opponent_points
        FROM analytics_team_games
        WHERE game_type IS NULL
        ORDER BY game_date DESC
        LIMIT 15
    """).fetchall()

    for row in rows:
        print(row)

    print("\n=== ORIGINAL GAME CLASSIFICATIONS ===")

    rows = con.execute("""
        SELECT
            g.gameType,
            g.gameSubtype,
            COUNT(*) AS games
        FROM games g
        WHERE g.gameId IN (
            SELECT game_id
            FROM analytics_team_games
            WHERE game_type IS NULL
        )
        GROUP BY 1, 2
        ORDER BY games DESC
    """).fetchall()

    for row in rows:
        print(row)

finally:
    con.close()
