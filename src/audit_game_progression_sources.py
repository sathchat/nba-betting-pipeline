
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "nba.duckdb"

KEYWORDS = [
    "quarter", "period", "score", "lead",
    "possession", "pace", "playbyplay",
    "play_by_play", "clock", "time",
    "minute", "starter", "bench",
    "substitution", "overtime",
    "offensive", "defensive",
]

con = duckdb.connect(
    str(DB_PATH),
    read_only=True,
)

try:
    tables = [
        row[0]
        for row in con.execute(
            "SHOW TABLES"
        ).fetchall()
    ]

    print("\n=== AVAILABLE DATABASE TABLES ===")

    for table in tables:
        print(table)

    print("\n=== GAME PROGRESSION CANDIDATES ===")

    for table in tables:
        table_lower = table.lower()

        columns = [
            row[1]
            for row in con.execute(
                f"PRAGMA table_info('{table}')"
            ).fetchall()
        ]

        matches = [
            col
            for col in columns
            if any(
                word in col.lower()
                for word in KEYWORDS
            )
        ]

        relevant_table = any(
            word in table_lower
            for word in [
                "game",
                "team_statistics",
                "play",
                "period",
                "quarter",
                "possession",
            ]
        )

        if matches and relevant_table:
            print(f"\n{table}")
            for col in matches:
                print(f"  {col}")

    print("\n=== ORIGINAL MINUTES SOURCE ===")

    raw_cols = [
        row[1]
        for row in con.execute(
            "PRAGMA table_info('player_statistics')"
        ).fetchall()
    ]

    if "numMinutes" in raw_cols:

        sample = con.execute("""
            SELECT
                CAST(numMinutes AS VARCHAR)
                    AS original_minutes,
                COUNT(*) AS records
            FROM player_statistics
            WHERE gameId LIKE '224%'
              AND numMinutes IS NOT NULL
            GROUP BY 1
            ORDER BY records DESC
            LIMIT 25
        """).df()

        print(sample.to_string(index=False))

    else:
        print("Original numMinutes column not found.")

    print("\n=== SOURCE INSPECTION COMPLETE ===")
    print("No database tables were modified.")

finally:
    con.close()
