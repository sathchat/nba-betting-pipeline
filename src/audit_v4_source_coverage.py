
from pathlib import Path
import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "nba.duckdb"

START_SEASON = 2015
END_SEASON = 2024

SOURCES = {
    "team_statistics": [
        "biggestLead",
        "leadChanges",
        "timesTied",
        "benchPoints",
        "numMinutes",
    ],
    "team_statistics_extended": [
        "possessions",
        "pace",
        "estimatedPace",
        "offensiveRating",
        "defensiveRating",
        "estimatedOffensiveRating",
        "estimatedDefensiveRating",
    ],
}

def quote(identifier):
    return '"' + identifier.replace('"', '""') + '"'

con = duckdb.connect(str(DB), read_only=True)

try:
    for table, wanted in SOURCES.items():

        schema = [
            row[1] for row in con.execute(
                f"PRAGMA table_info('{table}')"
            ).fetchall()
        ]

        lookup = {
            name.lower(): name for name in schema
        }

        game_col = lookup.get("gameid")
        team_col = lookup.get("teamid")

        if not game_col or not team_col:
            print(
                f"\n{table}: Cannot identify "
                "game/team keys."
            )
            print("Columns:", schema)
            continue

        available = [
            lookup[field.lower()]
            for field in wanted
            if field.lower() in lookup
        ]

        print(f"\n=== {table.upper()} ===")

        select_fields = [
            f"""
            MAX(
                TRY_CAST(
                    {quote(field)} AS DOUBLE
                )
            ) AS {quote(field)}
            """
            for field in available
        ]

        fields_sql = (
            ",\n".join(select_fields)
            if select_fields
            else "COUNT(*) AS record_count"
        )

        # Aggregate to one record per team-game
        # before joining to the season schedule.
        sql = f"""
        WITH source AS (
            SELECT
                CAST({quote(game_col)} AS VARCHAR)
                    AS game_id,
                TRY_CAST(
                    {quote(team_col)} AS BIGINT
                ) AS team_id,
                {fields_sql}
            FROM {table}
            GROUP BY 1, 2
        ),
        joined AS (
            SELECT
                t.season_start_year,
                s.*
            FROM regular_season_team_games_corrected t
            LEFT JOIN source s
              ON CAST(t.game_id AS VARCHAR) = s.game_id
             AND t.team_id = s.team_id
            WHERE t.season_start_year
                  BETWEEN ? AND ?
        )
        SELECT
            season_start_year,
            COUNT(*) AS team_games,
            COUNT(game_id) AS source_games,
            {", ".join(
                f"COUNT({quote(field)}) AS {quote(field)}"
                for field in available
            )}
        FROM joined
        GROUP BY 1
        ORDER BY 1
        """

        result = con.execute(
            sql,
            [START_SEASON, END_SEASON]
        ).df()

        for col in result.columns:
            if col in [
                "season_start_year",
                "team_games",
            ]:
                continue

            result[col] = (
                result[col]
                / result["team_games"]
                * 100
            ).round(1)

        print(
            "Coverage percentages "
            "(percentage of team-games):"
        )

        print(
            result.to_string(index=False)
        )

        print("\nFields not found:")
        missing = [
            field for field in wanted
            if field.lower() not in lookup
        ]

        print(missing if missing else "None")

finally:
    con.close()

print("\nV4 source coverage audit complete.")
print("No database tables were modified.")
