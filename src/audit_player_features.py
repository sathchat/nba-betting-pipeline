
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "nba.duckdb"

con = duckdb.connect(str(DB_PATH), read_only=True)

try:
    print("\n=== PLAYER DATA FEATURE AUDIT ===")

    columns = con.execute("""
        SELECT
            column_name,
            data_type
        FROM information_schema.columns
        WHERE table_name = 'player_statistics'
        ORDER BY ordinal_position
    """).fetchall()

    print("\n1. AVAILABLE PLAYER COLUMNS")

    for name, dtype in columns:
        print(f"{name:35s} {dtype}")

    names = {name for name, _ in columns}

    required = {"gameId", "personId", "playerteamId"}

    if not required.issubset(names):
        raise ValueError(
            f"Missing required columns: {required - names}"
        )

    print("\n2. PLAYER TABLE COVERAGE")

    summary = con.execute("""
        SELECT
            COUNT(*) AS player_rows,
            COUNT(DISTINCT gameId) AS unique_games,
            COUNT(DISTINCT personId) AS players,
            COUNT(*) FILTER (
                WHERE personId IS NULL
            ) AS missing_player_ids,
            COUNT(*) FILTER (
                WHERE playerteamId IS NULL
            ) AS missing_team_ids
        FROM player_statistics
    """).fetchone()

    labels = [
        "Player-game records",
        "Unique games",
        "Unique players",
        "Missing player IDs",
        "Missing team IDs",
    ]

    for label, value in zip(labels, summary):
        print(f"{label}: {value:,}")

    print("\n3. PLAYER COVERAGE BY NBA SEASON")

    rows = con.execute("""
        SELECT
            g.season_start_year,
            COUNT(DISTINCT g.game_id) AS team_games,
            COUNT(DISTINCT p.gameId) AS games_with_players,
            COUNT(p.personId) AS player_records,
            COUNT(DISTINCT p.personId) AS unique_players
        FROM (
            SELECT DISTINCT
                game_id,
                season_start_year
            FROM regular_season_team_games_corrected
        ) g
        LEFT JOIN player_statistics p
            ON g.game_id = p.gameId
        GROUP BY 1
        ORDER BY 1 DESC
    """).fetchall()

    print(
        "Season | Games | Player coverage | "
        "Player rows | Players"
    )

    for season, games, covered, records, players in rows:
        pct = 100 * covered / games if games else 0

        print(
            f"{season}: {games:5,d} | "
            f"{covered:5,d} ({pct:5.1f}%) | "
            f"{records:7,d} | {players:5,d}"
        )

    print("\n4. PLAYER MINUTES CANDIDATES")

    minute_columns = [
        name for name in names
        if "minute" in name.lower()
        or "time" in name.lower()
    ]

    print(minute_columns)

    print("\n5. SAMPLE PLAYER RECORDS")

    sample_cols = [
        "gameId",
        "personId",
        "playerteamId",
    ]

    optional_cols = [
        "numMinutes",
        "minutes",
        "points",
        "assists",
        "reboundsTotal",
        "turnovers",
        "fieldGoalsAttempted",
        "fieldGoalsMade",
    ]

    sample_cols += [
        c for c in optional_cols if c in names
    ]

    select_cols = ", ".join(
        '"' + c.replace('"', '""') + '"'
        for c in sample_cols
    )

    rows = con.execute(f"""
        SELECT {select_cols}
        FROM player_statistics
        WHERE gameId = '22500001'
        LIMIT 15
    """).fetchall()

    print("Columns:", sample_cols)

    for row in rows:
        print(row)

    print("\nPlayer feature audit complete!")

finally:
    con.close()
