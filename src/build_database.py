
from pathlib import Path
import duckdb

# Locate the project directory
ROOT = Path(__file__).resolve().parents[1]

# Input and output locations
DATA_DIR = ROOT / "data" / "historical"
DB_PATH = ROOT / "data" / "nba.duckdb"

# Table names and their corresponding CSV files
TABLES = {
    "games": "Games.csv",
    "team_statistics": "TeamStatistics.csv",
    "team_statistics_extended": "TeamStatisticsExtended.csv",
    "player_statistics": "PlayerStatistics.csv",
    "player_statistics_extended": "PlayerStatisticsExtended.csv",
    "players": "Players.csv",
    "team_histories": "TeamHistories.csv",
    "league_schedule": "LeagueSchedule26_27.csv",
}

# Handle the original TeamStatistics(1).csv filename
if not (DATA_DIR / "TeamStatistics.csv").exists():
    TABLES["team_statistics"] = "TeamStatistics(1).csv"

# Check that all files exist before starting
missing = [
    filename
    for filename in TABLES.values()
    if not (DATA_DIR / filename).is_file()
]

if missing:
    raise FileNotFoundError(
        f"Missing files in {DATA_DIR}: {missing}"
    )

DB_PATH.parent.mkdir(parents=True, exist_ok=True)

# Connect to DuckDB
con = duckdb.connect(str(DB_PATH))

try:
    print("Building historical NBA database...\n")

    for table_name, filename in TABLES.items():
        file_path = DATA_DIR / filename

        print(f"Importing {filename}...", flush=True)

        # Import as text first to preserve original values,
        # especially identifiers and older historical records.
        con.execute(
            f"""
            CREATE OR REPLACE TABLE {table_name} AS
            SELECT *
            FROM read_csv(
                ?,
                header = true,
                all_varchar = true
            )
            """,
            [str(file_path)]
        )

        row_count = con.execute(
            f"SELECT COUNT(*) FROM {table_name}"
        ).fetchone()[0]

        column_count = len(
            con.execute(
                f"DESCRIBE {table_name}"
            ).fetchall()
        )

        print(
            f"  Saved {row_count:,} rows "
            f"and {column_count} columns\n",
            flush=True
        )

    print("DATABASE SUMMARY")
    print("-" * 45)

    for (table_name,) in con.execute(
        "SHOW TABLES"
    ).fetchall():
        count = con.execute(
            f"SELECT COUNT(*) FROM {table_name}"
        ).fetchone()[0]

        print(f"{table_name}: {count:,} rows")

    # Basic validation
    duplicate_games = con.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT gameId
            FROM games
            GROUP BY gameId
            HAVING COUNT(*) > 1
        )
    """).fetchone()[0]

    duplicate_team_games = con.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT gameId, teamId
            FROM team_statistics
            GROUP BY gameId, teamId
            HAVING COUNT(*) > 1
        )
    """).fetchone()[0]

    print("\nBASIC VALIDATION")
    print(f"Duplicate game IDs: {duplicate_games:,}")
    print(
        "Duplicate team-game keys: "
        f"{duplicate_team_games:,}"
    )

    print(f"\nDatabase saved to: {DB_PATH}")
    print("Historical database build complete!")

finally:
    con.close()
