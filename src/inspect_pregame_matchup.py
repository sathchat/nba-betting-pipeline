
from pathlib import Path
import argparse

import duckdb
import pandas as pd

# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "nba.duckdb"

parser = argparse.ArgumentParser(
    description="Inspect one historical pregame matchup."
)

parser.add_argument(
    "--game-id",
    default=None,
    help="Historical NBA game ID to inspect.",
)

parser.add_argument(
    "--season",
    type=int,
    default=2024,
    help="Season starting year for automatic selection.",
)

args = parser.parse_args()


# ==========================================
# 2. HELPERS
# ==========================================

def columns(con, table):
    return [
        row[1]
        for row in con.execute(
            f"PRAGMA table_info('{table}')"
        ).fetchall()
    ]


def choose(available, *candidates, required=False):
    lookup = {
        name.lower(): name
        for name in available
    }

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    if required:
        raise ValueError(
            f"Could not find any of {candidates}.\n"
            f"Available columns: {available}"
        )

    return None


def q(name):
    return '"' + name.replace('"', '""') + '"'


def print_frame(frame, max_rows=20):
    if frame.empty:
        print("  No matching records.")
        return

    print(
        frame.head(max_rows).to_string(
            index=False,
            max_colwidth=25,
        )
    )

    if len(frame) > max_rows:
        print(
            f"  ... {len(frame) - max_rows} "
            "additional rows"
        )


def select_existing(frame, preferred):
    cols = [
        name
        for name in preferred
        if name in frame.columns
    ]

    return frame[cols] if cols else frame


def show_features(row, keywords, limit=35):
    matches = []

    for col, value in row.items():
        if any(
            keyword in col.lower()
            for keyword in keywords
        ):
            if pd.notna(value):
                matches.append({
                    "feature": col,
                    "value": value,
                })

    result = pd.DataFrame(matches)

    print_frame(result, max_rows=limit)

    if not result.empty and len(result) > limit:
        print(
            "  Use the DuckDB table to inspect "
            "the remaining feature columns."
        )


# ==========================================
# 3. CONNECT AND INSPECT SCHEMA
# ==========================================

con = duckdb.connect(
    str(DB_PATH),
    read_only=True,
)

try:
    model_table = "model_features_v3"
    team_table = "regular_season_team_games_corrected"
    player_table = "player_games_clean"
    rotation_table = "projected_rotation_players"

    model_cols = columns(con, model_table)
    team_cols = columns(con, team_table)
    player_cols = columns(con, player_table)
    rotation_cols = columns(con, rotation_table)

    model_game = choose(
        model_cols, "game_id", required=True
    )
    model_date = choose(
        model_cols, "game_date", required=True
    )
    model_season = choose(
        model_cols, "season_start_year",
        required=True
    )

    model_home = choose(
        model_cols, "home_team_id",
        required=True
    )
    model_away = choose(
        model_cols, "away_team_id",
        required=True
    )

    team_game = choose(
        team_cols, "game_id", required=True
    )
    team_id = choose(
        team_cols, "team_id", required=True
    )
    team_date = choose(
        team_cols, "game_date", required=True
    )
    team_name = choose(
        team_cols, "team_name", required=True
    )

    player_game = choose(
        player_cols, "game_id", required=True
    )
    player_team = choose(
        player_cols, "team_id", required=True
    )

    player_id = choose(
        player_cols,
        "person_id",
        "personId",
        "player_id",
    )

    player_date = choose(
        player_cols,
        "game_date",
        "gameDate",
    )

    rotation_game = choose(
        rotation_cols,
        "game_id",
        "target_game_id",
        "upcoming_game_id",
        required=True,
    )

    rotation_team = choose(
        rotation_cols,
        "team_id",
        "target_team_id",
        required=True,
    )

    print("\n=== PRE-GAME MATCHUP INSPECTOR ===")
    print(f"Database: {DB_PATH}")

    # ======================================
    # 4. SELECT MATCHUP
    # ======================================

    if args.game_id:
        match = con.execute(
            f"""
            SELECT *
            FROM {model_table}
            WHERE {q(model_game)} = ?
            """,
            [str(args.game_id)],
        ).df()

    else:
        match = con.execute(
            f"""
            SELECT *
            FROM {model_table}
            WHERE {q(model_season)} = ?
            ORDER BY {q(model_date)} DESC,
                     {q(model_game)} DESC
            LIMIT 1
            """,
            [args.season],
        ).df()

    if len(match) != 1:
        raise ValueError(
            "Expected one matchup. "
            f"Found {len(match)}."
        )

    game = match.iloc[0]
    game_id = str(game[model_game])
    game_date = pd.Timestamp(
        game[model_date]
    ).normalize()

    home_id = int(game[model_home])
    away_id = int(game[model_away])

    current_teams = con.execute(
        f"""
        SELECT *
        FROM {team_table}
        WHERE {q(team_game)} = ?
        """,
        [game_id],
    ).df()

    if len(current_teams) != 2:
        raise ValueError(
            "Expected two team rows for matchup."
        )

    team_names = {
        int(row[team_id]): row[team_name]
        for _, row in current_teams.iterrows()
    }

    print("\n=== UPCOMING MATCHUP ===")

    print(f"Game ID: {game_id}")
    print(f"Date: {game_date.date()}")
    print(f"Season: {game[model_season]}")
    print(f"Home: {team_names.get(home_id, home_id)}")
    print(f"Away: {team_names.get(away_id, away_id)}")

    if "elo_home_win_probability" in game.index:
        print(
            "Pregame Elo home win probability: "
            f"{game['elo_home_win_probability']:.2%}"
        )

    # ======================================
    # 5. AUDIT BOTH TEAMS
    # ======================================

    for side, current_team_id in [
        ("HOME", home_id),
        ("AWAY", away_id),
    ]:

        name = team_names.get(
            current_team_id,
            str(current_team_id),
        )

        print("\n" + "=" * 68)
        print(f"{side} TEAM: {name}")
        print("=" * 68)

        # ----------------------------------
        # A. LAST COMPLETED TEAM GAME
        # ----------------------------------

        previous = con.execute(
            f"""
            SELECT *
            FROM {team_table}
            WHERE {q(team_id)} = ?
              AND {q(team_date)} < ?
            ORDER BY {q(team_date)} DESC,
                     {q(team_game)} DESC
            LIMIT 1
            """,
            [current_team_id, game_date],
        ).df()

        print("\n--- PREVIOUS TEAM GAME ---")

        if previous.empty:
            print("No previous game found.")
            continue

        prev = previous.iloc[0]
        prev_game_id = str(prev[team_game])
        prev_date = pd.Timestamp(
            prev[team_date]
        ).normalize()

        print(f"Date: {prev_date.date()}")
        print(f"Game ID: {prev_game_id}")

        previous_matchup = con.execute(
            f"""
            SELECT *
            FROM {team_table}
            WHERE {q(team_game)} = ?
            """,
            [prev_game_id],
        ).df()

        preferred_team_cols = [
            team_id,
            team_name,
            "home",
            "team_points",
            "opponent_points",
            "points",
            "won",
            "win",
        ]

        print_frame(
            select_existing(
                previous_matchup,
                preferred_team_cols,
            )
        )

        # ----------------------------------
        # B. PREVIOUS GAME PLAYER BOX SCORE
        # ----------------------------------

        print(
            "\n--- PLAYERS FROM THE PREVIOUS GAME ---"
        )

        players = con.execute(
            f"""
            SELECT *
            FROM {player_table}
            WHERE {q(player_game)} = ?
              AND {q(player_team)} = ?
            """,
            [prev_game_id, current_team_id],
        ).df()

        minutes_col = choose(
            list(players.columns),
            "minutes_rank_value",
            "numMinutes",
            "num_minutes",
        )

        if minutes_col:
            players["_minutes_sort"] = (
                pd.to_numeric(
                    players[minutes_col],
                    errors="coerce",
                )
            )

            players = players.sort_values(
                "_minutes_sort",
                ascending=False,
            )

        name_fields = [
            c for c in [
                "first_name",
                "last_name",
                "firstName",
                "lastName",
                "player_name",
                "person_id",
                "personId",
            ]
            if c in players.columns
        ]

        stat_fields = [
            c for c in [
                "numMinutes",
                "num_minutes",
                "minutes_rank_value",
                "points",
                "assists",
                "reboundsTotal",
                "rebounds_total",
                "turnovers",
                "plusMinusPoints",
            ]
            if c in players.columns
        ]

        print_frame(
            select_existing(
                players,
                name_fields + stat_fields,
            ),
            max_rows=20,
        )

        print(
            f"Player records: {len(players)}"
        )

        # ----------------------------------
        # C. PROJECTED UPCOMING ROTATION
        # ----------------------------------

        print(
            "\n--- V3 PROJECTED ROTATION ---"
        )

        rotation = con.execute(
            f"""
            SELECT *
            FROM {rotation_table}
            WHERE {q(rotation_game)} = ?
              AND {q(rotation_team)} = ?
            """,
            [game_id, current_team_id],
        ).df()

        rank_col = choose(
            list(rotation.columns),
            "projected_rank",
            "rotation_rank",
            "rank",
        )

        if rank_col and not rotation.empty:
            rotation = rotation.sort_values(
                rank_col
            )

        preferred_rotation_cols = [
            "projected_rank",
            "rotation_rank",
            "rank",
            "person_id",
            "player_id",
            "first_name",
            "last_name",
            "player_name",
            "recent_minutes_5",
            "recent_points_5",
            "recent_assists_5",
            "recent_rebounds_5",
            "recent_turnovers_5",
            "last_played_date",
        ]

        if rotation.empty:
            print(
                "No projections found under this "
                "game/team key."
            )
            print(
                "Rotation schema:",
                rotation_cols,
            )
        else:
            print_frame(
                select_existing(
                    rotation,
                    preferred_rotation_cols,
                ),
                max_rows=15,
            )

            print(
                f"Projected candidates: {len(rotation)}"
            )

        # ----------------------------------
        # D. RECENT HISTORIES OF PROJECTED 5
        # ----------------------------------

        print(
            "\n--- INDIVIDUAL RECENT-GAME HISTORIES ---"
        )

        rotation_player_id = choose(
            rotation_cols,
            "person_id",
            "player_id",
            "personId",
        )

        if (
            rotation.empty
            or not rotation_player_id
            or not player_id
            or not player_date
        ):
            print(
                "Individual history unavailable "
                "with current column mapping."
            )
        else:
            projected_five = rotation.head(5)

            for _, selected in projected_five.iterrows():
                pid = selected[rotation_player_id]

                history = con.execute(
                    f"""
                    SELECT *
                    FROM {player_table}
                    WHERE {q(player_id)} = ?
                      AND {q(player_team)} = ?
                      AND {q(player_date)} < ?
                    ORDER BY {q(player_date)} DESC,
                             {q(player_game)} DESC
                    LIMIT 5
                    """,
                    [
                        pid,
                        current_team_id,
                        game_date,
                    ],
                ).df()

                print(f"\nPlayer ID: {pid}")

                preferred_history_cols = [
                    player_date,
                    player_game,
                    "firstName",
                    "lastName",
                    "first_name",
                    "last_name",
                    "numMinutes",
                    "minutes_rank_value",
                    "points",
                    "assists",
                    "reboundsTotal",
                    "rebounds_total",
                    "turnovers",
                ]

                print_frame(
                    select_existing(
                        history,
                        preferred_history_cols,
                    ),
                    max_rows=5,
                )

                if not history.empty:
                    dates = pd.to_datetime(
                        history[player_date]
                    ).dt.normalize()

                    if (dates >= game_date).any():
                        raise ValueError(
                            "LEAKAGE: player history "
                            "is not before matchup!"
                        )

        # ----------------------------------
        # E. PREGAME MODEL FEATURES
        # ----------------------------------

        print(
            "\n--- PREGAME FEATURE SNAPSHOT ---"
        )

        side_prefix = side.lower()

        important_keywords = [
            f"{side_prefix}_",
        ]

        selected_features = {
            key: value
            for key, value in game.items()
            if any(
                key.lower().startswith(k)
                for k in important_keywords
            )
            and any(
                token in key.lower()
                for token in [
                    "lag1",
                    "roll3",
                    "recent",
                    "projected",
                    "rotation",
                    "rest",
                ]
            )
        }

        show_features(
            pd.Series(selected_features),
            keywords=[""],
            limit=45,
        )

        # ----------------------------------
        # F. DATE CHECK
        # ----------------------------------

        if prev_date >= game_date:
            raise ValueError(
                "LEAKAGE: previous team game "
                "is not before matchup!"
            )

        print(
            "\nDate validation: PASS "
            "(previous game before matchup)"
        )

    # ======================================
    # 6. FINAL NOTE
    # ======================================

    print("\n" + "=" * 68)
    print("INSPECTION COMPLETE")
    print("=" * 68)

    print(
        "This script inspected historical inputs "
        "without displaying the target game's result."
    )

    print(
        "Important: date checks on displayed records "
        "do not prove every V3 feature is leakage-free."
    )

    print(
        "Minute values are provisional ranking proxies "
        "until their source encoding is confirmed."
    )

finally:
    con.close()
