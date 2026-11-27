
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "nba.duckdb"

con = duckdb.connect(str(DB_PATH), read_only=True)

try:
    table = "model_features_v1"

    print("\n=== FEATURE DATASET AUDIT ===")

    total, games, duplicates = con.execute(f"""
        SELECT
            COUNT(*),
            COUNT(DISTINCT game_id),
            COUNT(*) - COUNT(DISTINCT game_id)
        FROM {table}
    """).fetchone()

    print(f"Rows: {total:,}")
    print(f"Unique games: {games:,}")
    print(f"Duplicate game IDs: {duplicates:,}")

    if duplicates:
        raise ValueError("Duplicate game IDs detected.")

    # ==========================================
    # 1. COLUMN MISSINGNESS
    # ==========================================

    columns = con.execute(
        f"PRAGMA table_info('{table}')"
    ).fetchall()

    column_names = [row[1] for row in columns]

    missingness = []

    for column in column_names:
        # Column names come from DuckDB's own schema.
        quoted = '"' + column.replace('"', '""') + '"'

        count = con.execute(f"""
            SELECT COUNT(*)
            FROM {table}
            WHERE {quoted} IS NULL
        """).fetchone()[0]

        missingness.append((
            column,
            count,
            100 * count / total
        ))

    missingness.sort(
        key=lambda x: x[1],
        reverse=True
    )

    print("\n=== TOP 25 COLUMNS BY MISSINGNESS ===")

    for name, count, percent in missingness[:25]:
        print(
            f"{name:45s} "
            f"{count:7,d} missing "
            f"({percent:5.1f}%)"
        )

    # ==========================================
    # 2. EARLY-SEASON HISTORY
    # ==========================================

    print("\n=== GAMES WITHOUT CURRENT-SEASON HISTORY ===")

    rows = con.execute(f"""
        SELECT
            season_start_year,
            COUNT(*) FILTER (
                WHERE home_games_played_pre = 0
            ) AS home_openers,
            COUNT(*) FILTER (
                WHERE away_games_played_pre = 0
            ) AS away_openers
        FROM {table}
        GROUP BY 1
        ORDER BY 1 DESC
        LIMIT 15
    """).fetchall()

    for row in rows:
        print(row)

    # ==========================================
    # 3. LOGICAL CONSISTENCY
    # ==========================================

    print("\n=== LOGICAL FEATURE CHECKS ===")

    checks = {
        "Missing Elo": """
            home_elo_pre IS NULL
            OR away_elo_pre IS NULL
        """,

        "Invalid Elo probability": """
            elo_home_win_probability NOT BETWEEN 0 AND 1
            OR elo_home_win_probability IS NULL
        """,

        "Invalid game counts": """
            home_games_played_pre < 0
            OR away_games_played_pre < 0
        """,

        "Negative rest days": """
            home_rest_days < 0
            OR away_rest_days < 0
        """,

        "Win rates outside 0-1": """
            home_season_avg_win_numeric NOT BETWEEN 0 AND 1
            OR away_season_avg_win_numeric NOT BETWEEN 0 AND 1
        """,

        "Incorrect Elo differences": """
            ABS(
                elo_difference_pre
                - (home_elo_pre - away_elo_pre)
            ) > 0.000001
        """,

        "Opening-game feature leakage": """
            (home_games_played_pre = 0
             AND home_season_avg_margin IS NOT NULL)
            OR
            (away_games_played_pre = 0
             AND away_season_avg_margin IS NOT NULL)
        """,
    }

    for name, condition in checks.items():
        result = con.execute(f"""
            SELECT COUNT(*)
            FROM {table}
            WHERE {condition}
        """).fetchone()[0]

        print(f"{name}: {result:,}")

    # ==========================================
    # 4. SOURCE COVERAGE
    # ==========================================

    print("\n=== RECENT SEASON COVERAGE ===")

    rows = con.execute(f"""
        SELECT
            season_start_year,
            COUNT(*) AS games,
            COUNT(DISTINCT home_team_id) AS home_teams,
            COUNT(DISTINCT away_team_id) AS away_teams
        FROM {table}
        WHERE season_start_year >= 2015
        GROUP BY 1
        ORDER BY 1
    """).fetchall()

    for row in rows:
        print(row)

    print("\nFeature audit completed.")

finally:
    con.close()
