
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "nba.duckdb"
OUT = ROOT / "data" / "results"
OUT.mkdir(parents=True, exist_ok=True)

# Audit development seasons only.
START_SEASON = 2019
END_SEASON = 2024

con = duckdb.connect(str(DB), read_only=True)

try:
    player_columns = [
        row[1]
        for row in con.execute(
            "PRAGMA table_info('player_games_clean')"
        ).fetchall()
    ]

    player_id_column = next(
        (
            c for c in ["person_id", "personId", "player_id"]
            if c in player_columns
        ),
        None,
    )

    if player_id_column is None:
        raise ValueError("Player ID column not found.")

    sql = f"""
    WITH schedule AS (
        SELECT
            game_id,
            team_id,
            season_start_year,
            CAST(game_date AS DATE) AS game_date,
            ROW_NUMBER() OVER (
                PARTITION BY team_id, season_start_year
                ORDER BY game_date, game_id
            ) AS game_number
        FROM regular_season_team_games_corrected
        WHERE season_start_year BETWEEN
              {START_SEASON} AND {END_SEASON}
    ),

    projected AS (
        SELECT
            p.game_id,
            p.team_id,
            CAST(p.player_id AS VARCHAR) AS player_id,
            p.first_name || ' ' || p.last_name AS player,
            p.projected_rank,
            s.season_start_year,
            s.game_date AS target_date,
            s.game_number AS target_number
        FROM projected_rotation_players p
        JOIN schedule s
          ON p.game_id = s.game_id
         AND p.team_id = s.team_id
        WHERE p.projected_rank <= 5
    ),

    previous_games AS (
        SELECT
            p.*,
            s.game_id AS previous_game_id,
            p.target_number - s.game_number AS games_ago
        FROM projected p
        LEFT JOIN schedule s
          ON s.team_id = p.team_id
         AND s.season_start_year = p.season_start_year
         AND s.game_number < p.target_number
         AND s.game_number >= p.target_number - 7
         AND s.game_date < p.target_date
    ),

    player_participation AS (
        SELECT
            g.*,
            CASE
                WHEN pg.game_id IS NOT NULL THEN 1
                ELSE 0
            END AS played
        FROM previous_games g
        LEFT JOIN player_games_clean pg
          ON pg.game_id = g.previous_game_id
         AND pg.team_id = g.team_id
         AND CAST(pg."{player_id_column}" AS VARCHAR)
             = g.player_id
         AND pg.minutes_rank_value > 0
    )

    SELECT
        game_id,
        team_id,
        player_id,
        player,
        projected_rank,
        season_start_year,
        COUNT(previous_game_id) AS prior_team_games,
        SUM(played) AS played_last_7,
        MIN(
            CASE WHEN played = 1
                 THEN games_ago
            END
        ) AS most_recent_appearance,
        MAX(
            CASE WHEN games_ago = 1
                 THEN played
                 ELSE 0
            END
        ) AS played_previous_game
    FROM player_participation
    GROUP BY
        game_id,
        team_id,
        player_id,
        player,
        projected_rank,
        season_start_year
    ORDER BY
        season_start_year,
        game_id,
        team_id,
        projected_rank
    """

    df = con.execute(sql).df()

finally:
    con.close()

if df.empty:
    raise ValueError("No projected rotations found.")

if df.duplicated(
    ["game_id", "team_id", "player_id"]
).any():
    raise ValueError("Duplicate player projections.")

df["missed_consecutively"] = (
    df["most_recent_appearance"] - 1
)

df["absent_previous_game"] = (
    (df["prior_team_games"] > 0)
    & (df["played_previous_game"] == 0)
)

df["missed_3plus"] = (
    df["missed_consecutively"] >= 3
)

df["played_3_or_fewer_of_7"] = (
    (df["prior_team_games"] >= 7)
    & (df["played_last_7"] <= 3)
)

print("\n=== PROJECTED TOP-FIVE RECENCY AUDIT ===")
print(f"Projected player slots: {len(df):,}")
print(f"Unique games: {df['game_id'].nunique():,}")

print("\n=== BY SEASON ===")

summary = (
    df.groupby("season_start_year")
    .agg(
        projected_slots=("player_id", "size"),
        absent_previous_game=("absent_previous_game", "mean"),
        missed_3plus=("missed_3plus", "mean"),
        played_3_or_fewer=("played_3_or_fewer_of_7", "mean"),
    )
    .reset_index()
)

for col in [
    "absent_previous_game",
    "missed_3plus",
    "played_3_or_fewer",
]:
    summary[col] *= 100

print(
    summary.to_string(
        index=False,
        formatters={
            "absent_previous_game": "{:.2f}%".format,
            "missed_3plus": "{:.2f}%".format,
            "played_3_or_fewer": "{:.2f}%".format,
        },
    )
)

print("\n=== GAMES WITH QUESTIONABLE PROJECTED TOP FIVES ===")

game_summary = (
    df.groupby(["season_start_year", "game_id"])
    .agg(
        any_absent=("absent_previous_game", "max"),
        any_missed_3plus=("missed_3plus", "max"),
    )
    .reset_index()
)

print(
    "Games with at least one projected top-five player "
    "absent from the previous game: "
    f"{game_summary['any_absent'].mean():.2%}"
)

print(
    "Games with at least one projected top-five player "
    "missing 3+ consecutive games: "
    f"{game_summary['any_missed_3plus'].mean():.2%}"
)

print("\n=== EXAMPLES OF STALE PROJECTIONS ===")

examples = (
    df.loc[df["missed_3plus"]]
    .sort_values(
        ["missed_consecutively", "projected_rank"],
        ascending=[False, True],
    )
    .head(15)
)

print(
    examples[
        [
            "season_start_year",
            "game_id",
            "player",
            "projected_rank",
            "missed_consecutively",
            "played_last_7",
        ]
    ].to_string(index=False)
    if not examples.empty
    else "No cases found."
)

details_path = OUT / "rotation_recency_details.csv"
summary_path = OUT / "rotation_recency_summary.csv"

df.to_csv(details_path, index=False)
summary.to_csv(summary_path, index=False)

print("\nSaved:")
print(details_path)
print(summary_path)
print("\nAudit complete. Reserved 2025 season excluded.")
