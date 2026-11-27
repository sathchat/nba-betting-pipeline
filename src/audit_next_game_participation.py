
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "nba.duckdb"
RESULTS = ROOT / "data" / "results"

INPUT = RESULTS / "rotation_recency_details.csv"

START_SEASON = 2019
END_SEASON = 2024

# ==========================================
# 1. LOAD HISTORICAL PROJECTIONS
# ==========================================

df = pd.read_csv(
    INPUT,
    dtype={
        "game_id": "string",
        "player_id": "string",
    },
)

df = df.loc[
    df["season_start_year"].between(
        START_SEASON, END_SEASON
    )
].copy()

df["team_id"] = pd.to_numeric(
    df["team_id"]
).astype("int64")

if df.duplicated(
    ["game_id", "team_id", "player_id"]
).any():
    raise ValueError("Duplicate projected players.")

print("\n=== NEXT-GAME PARTICIPATION AUDIT ===")
print(f"Projected player slots: {len(df):,}")

# ==========================================
# 2. GET ACTUAL PLAYER PARTICIPATION
# ==========================================

con = duckdb.connect(str(DB), read_only=True)

try:
    player_columns = [
        row[1]
        for row in con.execute(
            "PRAGMA table_info('player_games_clean')"
        ).fetchall()
    ]

    player_id_col = next(
        (
            c for c in [
                "person_id",
                "personId",
                "player_id",
            ]
            if c in player_columns
        ),
        None,
    )

    if player_id_col is None:
        raise ValueError(
            "Player ID column not found."
        )

    # Use positive playing time to distinguish
    # actual participation from DNP records.
    #
    # Exclude team-games without enough player
    # data to reliably identify participation.

    actual = con.execute(f"""
        WITH participating_players AS (
            SELECT DISTINCT
                pg.game_id,
                pg.team_id,
                CAST(
                    pg."{player_id_col}" AS VARCHAR
                ) AS player_id
            FROM player_games_clean pg
            JOIN regular_season_team_games_corrected tg
              ON pg.game_id = tg.game_id
             AND pg.team_id = tg.team_id
            WHERE tg.season_start_year
                  BETWEEN ? AND ?
              AND pg.minutes_rank_value > 0
              AND NOT tg.requires_boxscore_review
        ),
        covered_team_games AS (
            SELECT
                game_id,
                team_id
            FROM participating_players
            GROUP BY game_id, team_id
            HAVING COUNT(*) >= 5
        )
        SELECT
            p.game_id,
            p.team_id,
            p.player_id
        FROM participating_players p
        JOIN covered_team_games c
          ON p.game_id = c.game_id
         AND p.team_id = c.team_id
    """, [START_SEASON, END_SEASON]).df()

finally:
    con.close()

actual["game_id"] = actual[
    "game_id"
].astype("string")

actual["player_id"] = actual[
    "player_id"
].astype("string")

actual["team_id"] = actual[
    "team_id"
].astype("int64")

# Retain only team-games with usable box scores.
covered = actual[
    ["game_id", "team_id"]
].drop_duplicates()

df = df.merge(
    covered.assign(covered=True),
    on=["game_id", "team_id"],
    how="inner",
    validate="many_to_one",
)

# Label projected players who actually played.
df = df.merge(
    actual.assign(played_next_game=1),
    on=["game_id", "team_id", "player_id"],
    how="left",
    validate="one_to_one",
)

df["played_next_game"] = (
    df["played_next_game"]
    .fillna(0)
    .astype(int)
)

# ==========================================
# 3. FILTER MEANINGFUL PREGAME HISTORIES
# ==========================================

# A player with no observed previous
# appearance has an undefined missed streak.
df = df.loc[
    df["prior_team_games"] > 0
].copy()

df = df.dropna(
    subset=["missed_consecutively"]
)

df["missed_consecutively"] = (
    df["missed_consecutively"].astype(int)
)

df["played_last_7"] = (
    df["played_last_7"].astype(int)
)

print(
    f"Evaluated projected slots: {len(df):,}"
)

print(
    "Overall next-game participation rate: "
    f"{df['played_next_game'].mean():.2%}"
)

# ==========================================
# 4. PARTICIPATION BY MISSED-GAME STREAK
# ==========================================

print("\n=== BY CONSECUTIVE GAMES MISSED ===")

streak = (
    df.groupby("missed_consecutively")
    .agg(
        projected_slots=("player_id", "size"),
        next_game_participation=(
            "played_next_game", "mean"
        ),
    )
    .reset_index()
    .sort_values("missed_consecutively")
)

print(
    streak.to_string(
        index=False,
        formatters={
            "next_game_participation":
                "{:.2%}".format,
        },
    )
)

# ==========================================
# 5. PARTICIPATION BY LAST-SEVEN FREQUENCY
# ==========================================

print("\n=== BY APPEARANCES IN LAST 7 ===")

last_seven = df.loc[
    df["prior_team_games"] >= 7
].copy()

frequency = (
    last_seven.groupby("played_last_7")
    .agg(
        projected_slots=("player_id", "size"),
        next_game_participation=(
            "played_next_game", "mean"
        ),
    )
    .reset_index()
    .sort_values("played_last_7")
)

print(
    frequency.to_string(
        index=False,
        formatters={
            "next_game_participation":
                "{:.2%}".format,
        },
    )
)

# ==========================================
# 6. PARTICIPATION BY PROJECTED RANK
# ==========================================

print("\n=== BY PROJECTED RANK ===")

rank = (
    df.groupby("projected_rank")
    .agg(
        projected_slots=("player_id", "size"),
        next_game_participation=(
            "played_next_game", "mean"
        ),
    )
    .reset_index()
    .sort_values("projected_rank")
)

print(
    rank.head(10).to_string(
        index=False,
        formatters={
            "next_game_participation":
                "{:.2%}".format,
        },
    )
)

# ==========================================
# 7. SAVE RESULTS
# ==========================================

streak.to_csv(
    RESULTS / "participation_by_missed_streak.csv",
    index=False,
)

frequency.to_csv(
    RESULTS / "participation_by_recent_frequency.csv",
    index=False,
)

rank.to_csv(
    RESULTS / "participation_by_rotation_rank.csv",
    index=False,
)

print("\nParticipation audit complete.")
print("2025-26 held out from analysis.")
