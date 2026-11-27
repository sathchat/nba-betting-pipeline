
from pathlib import Path
import argparse

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "nba.duckdb"

parser = argparse.ArgumentParser()
parser.add_argument(
    "--game-id",
    default="22401200",
)
args = parser.parse_args()

con = duckdb.connect(
    str(DB_PATH),
    read_only=True,
)

try:
    game = con.execute("""
        SELECT
            game_id,
            game_date,
            home_team_id,
            away_team_id
        FROM model_features_v3
        WHERE game_id = ?
    """, [args.game_id]).df()

    if len(game) != 1:
        raise ValueError("Game not found.")

    matchup = game.iloc[0]
    target_date = pd.Timestamp(
        matchup["game_date"]
    ).normalize()

    player_cols = [
        row[1] for row in con.execute(
            "PRAGMA table_info('player_games_clean')"
        ).fetchall()
    ]

    player_id_col = next(
        (
            col for col in [
                "person_id", "personId", "player_id"
            ]
            if col in player_cols
        ),
        None
    )

    if player_id_col is None:
        raise ValueError(
            "Cannot find player ID in player_games_clean."
        )

    print("\n=== PROJECTED ROTATION RECENCY AUDIT ===")
    print(f"Game: {args.game_id}")
    print(f"Date: {target_date.date()}")

    for side, team_id in [
        ("HOME", int(matchup["home_team_id"])),
        ("AWAY", int(matchup["away_team_id"])),
    ]:
        team_games = con.execute("""
            SELECT game_id, game_date
            FROM regular_season_team_games_corrected
            WHERE team_id = ?
              AND game_date < ?
            ORDER BY game_date DESC, game_id DESC
        """, [team_id, target_date]).df()

        team_games["game_date"] = pd.to_datetime(
            team_games["game_date"]
        ).dt.normalize()

        recent_seven = set(
            team_games.head(7)["game_id"].astype(str)
        )

        rotation = con.execute("""
            SELECT *
            FROM projected_rotation_players
            WHERE game_id = ?
              AND team_id = ?
            ORDER BY projected_rank
        """, [args.game_id, team_id]).df()

        records = []

        for _, player in rotation.iterrows():
            pid = str(player["player_id"])

            history = con.execute(f"""
                SELECT game_id, game_date
                FROM player_games_clean
                WHERE CAST("{player_id_col}" AS VARCHAR) = ?
                  AND team_id = ?
                  AND game_date < ?
                  AND minutes_rank_value > 0
                ORDER BY game_date DESC, game_id DESC
            """, [
                pid,
                team_id,
                target_date,
            ]).df()

            if history.empty:
                last_date = None
                days_since = None
                missed_games = None
                played_last_7 = 0
            else:
                history["game_date"] = pd.to_datetime(
                    history["game_date"]
                ).dt.normalize()

                last_date = history.iloc[0]["game_date"]

                days_since = (
                    target_date - last_date
                ).days

                missed_games = int(
                    (team_games["game_date"] > last_date)
                    .sum()
                )

                played_last_7 = len(
                    set(history["game_id"].astype(str))
                    & recent_seven
                )

            name = " ".join([
                str(player.get("first_name", "")),
                str(player.get("last_name", "")),
            ]).strip()

            records.append({
                "rank": int(player["projected_rank"]),
                "player": name,
                "last_played":
                    last_date.date()
                    if last_date is not None
                    else None,
                "days_since": days_since,
                "consecutive_team_games_missed":
                    missed_games,
                "played_last_7": played_last_7,
                "recent_minutes_5":
                    player.get("recent_minutes_5"),
            })

        result = pd.DataFrame(records)

        print(f"\n=== {side} TEAM ===")

        if result.empty:
            print("No projected candidates.")
            continue

        print(
            result.head(15).to_string(
                index=False,
                max_colwidth=22,
            )
        )

        projected_five = result.head(5)

        print(
            "\nProjected top five with 3+ "
            "consecutive missed games:",
            int(
                (
                    projected_five[
                        "consecutive_team_games_missed"
                    ] >= 3
                ).sum()
            ),
        )

        print(
            "Projected top five absent from "
            "the team's last game:",
            int(
                (
                    projected_five[
                        "consecutive_team_games_missed"
                    ] >= 1
                ).sum()
            ),
        )

    print("\nAudit complete.")
    print(
        "Missing a game does not establish "
        "injury or official inactive status."
    )

finally:
    con.close()
