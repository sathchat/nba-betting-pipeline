
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "nba.duckdb"

con = duckdb.connect(str(DB_PATH), read_only=True)

try:
    print("\n=== GAME TYPES ===")

    results = con.execute("""
        SELECT
            game_type,
            COUNT(*) AS team_records,
            COUNT(DISTINCT game_id) AS games,
            MIN(game_date) AS earliest_date,
            MAX(game_date) AS latest_date
        FROM analytics_team_games
        GROUP BY game_type
        ORDER BY games DESC
    """).fetchall()

    for row in results:
        print(row)

    print("\n=== MISSING STATISTICS ===")

    results = con.execute("""
        SELECT
            COUNT(*) AS total_records,
            COUNT(*) FILTER (WHERE points IS NULL) AS missing_points,
            COUNT(*) FILTER (WHERE won IS NULL) AS missing_results,
            COUNT(*) FILTER (WHERE is_home IS NULL) AS missing_home,
            COUNT(*) FILTER (WHERE rebounds IS NULL) AS missing_rebounds,
            COUNT(*) FILTER (WHERE turnovers IS NULL) AS missing_turnovers
        FROM analytics_team_games
    """).fetchone()

    labels = [
        "Total records",
        "Missing points",
        "Missing results",
        "Missing home/away",
        "Missing rebounds",
        "Missing turnovers"
    ]

    for label, value in zip(labels, results):
        print(f"{label}: {value:,}")

finally:
    con.close()
