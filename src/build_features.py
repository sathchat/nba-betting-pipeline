
from pathlib import Path
import duckdb
import pandas as pd

# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "nba.duckdb"

# Candidate windows for later feature selection.
# These are NOT assumed to be optimal.
ROLLING_GAMES = (3, 7, 15, 30)

MEASURES = (
    "margin",
    "points",
    "opponent_points",
    "win_numeric",
)

con = duckdb.connect(str(DB_PATH))

try:
    # ==========================================
    # 2. LOAD CORRECTED GAMES
    # ==========================================

    print("Loading corrected regular-season games...")

    df = con.execute("""
        SELECT
            game_id,
            game_date,
            season_start_year,
            team_id,
            opponent_id,
            is_home,
            won,
            points,
            opponent_points
        FROM regular_season_team_games_corrected
    """).df()

    if df.empty:
        raise ValueError("Corrected game table is empty.")

    df["game_date"] = pd.to_datetime(df["game_date"])

    required = [
        "game_id", "game_date", "season_start_year",
        "team_id", "opponent_id", "is_home",
        "won", "points", "opponent_points"
    ]

    if df[required].isna().any().any():
        raise ValueError("Missing required game values.")

    if df.duplicated(["game_id", "team_id"]).any():
        raise ValueError("Duplicate team-game records.")

    checks = df.groupby("game_id").agg(
        teams=("team_id", "size"),
        homes=("is_home", "sum"),
        wins=("won", "sum"),
    )

    if (
        (checks["teams"] != 2)
        | (checks["homes"] != 1)
        | (checks["wins"] != 1)
    ).any():
        raise ValueError("Invalid game structure.")

    # Individual-game performance.
    df["margin"] = df["points"] - df["opponent_points"]
    df["win_numeric"] = df["won"].astype(float)

    # ==========================================
    # 3. CALCULATE TEAM HISTORY
    # ==========================================

    print("Calculating rolling and season statistics...")

    history = df.sort_values([
        "team_id",
        "season_start_year",
        "game_date",
        "game_id",
    ]).reset_index(drop=True)

    group_columns = ["team_id", "season_start_year"]

    groups = history.groupby(group_columns, sort=False)

    history["games_after"] = groups.cumcount() + 1

    feature_columns = ["games_after"]

    for metric in MEASURES:

        # Season-to-date performance, including
        # the completed game in this history row.
        column = f"season_avg_{metric}"

        history[column] = groups[metric].transform(
            lambda x: x.expanding(min_periods=1).mean()
        )

        feature_columns.append(column)

        # Rolling averages across different numbers
        # of completed games.
        for window in ROLLING_GAMES:

            column = f"rolling_{window}_{metric}"

            history[column] = groups[metric].transform(
                lambda x, w=window: x.rolling(
                    window=w,
                    min_periods=1
                ).mean()
            )

            feature_columns.append(column)

    # ==========================================
    # 4. CONSTRUCT PREGAME FEATURES
    # ==========================================

    print("Constructing leakage-free pregame history...")

    keys = [
        "game_id",
        "team_id",
        "season_start_year",
        "game_date",
    ]

    left = df[keys].sort_values(
        ["game_date", "game_id"]
    ).copy()

    right = history[
        [
            "team_id",
            "season_start_year",
            "game_date",
        ] + feature_columns
    ].rename(
        columns={"game_date": "previous_game_date"}
    )

    right = right.sort_values("previous_game_date")

    # Crucial: allow_exact_matches=False
    #
    # The history must come from a date BEFORE
    # the game being predicted.
    #
    # This also protects against same-day
    # historical doubleheaders.
    pre = pd.merge_asof(
        left,
        right,
        left_on="game_date",
        right_on="previous_game_date",
        by=["team_id", "season_start_year"],
        direction="backward",
        allow_exact_matches=False,
    )

    pre.rename(
        columns={"games_after": "games_played_pre"},
        inplace=True,
    )

    pre["games_played_pre"] = (
        pre["games_played_pre"]
        .fillna(0)
        .astype("int32")
    )

    # ==========================================
    # 5. REST AND SCHEDULE FEATURES
    # ==========================================

    # A game played the next day has zero rest days.
    # Season openers have missing rest information.
    pre["rest_days"] = (
        pre["game_date"] - pre["previous_game_date"]
    ).dt.days - 1

    pre["back_to_back"] = (
        pre["rest_days"].eq(0).astype("int8")
    )

    pre["rest_days_capped"] = (
        pre["rest_days"].clip(upper=10)
    )

    # ==========================================
    # 6. PREVIOUS-SEASON COMPARISONS
    # ==========================================

    print("Calculating previous-season comparisons...")

    # Previous-season final averages.
    # These are known before the new season begins.
    previous_final = history.groupby(
        group_columns, sort=False
    ).tail(1)[[
        "team_id",
        "season_start_year",
        "games_after",
        "season_avg_margin",
        "season_avg_win_numeric",
    ]].copy()

    previous_final["season_start_year"] += 1

    previous_final.rename(columns={
        "games_after": "previous_season_games",
        "season_avg_margin":
            "previous_season_final_margin",
        "season_avg_win_numeric":
            "previous_season_final_win_rate",
    }, inplace=True)

    pre = pre.merge(
        previous_final,
        on=["team_id", "season_start_year"],
        how="left",
        validate="many_to_one",
    )

    # Compare teams at the same number of
    # completed games in consecutive seasons.
    previous_stage = history[[
        "team_id",
        "season_start_year",
        "games_after",
        "season_avg_margin",
        "season_avg_win_numeric",
    ]].copy()

    previous_stage["season_start_year"] += 1

    previous_stage.rename(columns={
        "games_after": "games_played_pre",
        "season_avg_margin":
            "previous_same_stage_margin",
        "season_avg_win_numeric":
            "previous_same_stage_win_rate",
    }, inplace=True)

    pre = pre.merge(
        previous_stage,
        on=[
            "team_id",
            "season_start_year",
            "games_played_pre",
        ],
        how="left",
        validate="many_to_one",
    )

    pre["yoy_same_stage_margin_delta"] = (
        pre["season_avg_margin"]
        - pre["previous_same_stage_margin"]
    )

    pre["yoy_same_stage_win_rate_delta"] = (
        pre["season_avg_win_numeric"]
        - pre["previous_same_stage_win_rate"]
    )

    # ==========================================
    # 7. CHECK FOR FUTURE-DATA LEAKAGE
    # ==========================================

    invalid_history = (
        pre["previous_game_date"].notna()
        & (
            pre["previous_game_date"]
            >= pre["game_date"]
        )
    )

    if invalid_history.any():
        raise ValueError(
            "Future or same-day game data leaked into features."
        )

    if len(pre) != len(df):
        raise ValueError(
            "Feature construction changed the row count."
        )

    # ==========================================
    # 8. CREATE HOME/AWAY GAME FEATURES
    # ==========================================

    print("Combining home and away team features...")

    calculated = [
        column
        for column in pre.columns
        if column not in keys + ["previous_game_date"]
    ]

    base = df[[
        "game_id",
        "game_date",
        "season_start_year",
        "team_id",
        "opponent_id",
        "is_home",
        "won",
    ]].merge(
        pre[keys + calculated],
        on=keys,
        how="left",
        validate="one_to_one",
    )

    home = base.loc[base["is_home"]].copy()
    away = base.loc[~base["is_home"]].copy()

    home.rename(columns={
        "team_id": "home_team_id",
        "won": "home_win",
        **{
            c: f"home_{c}"
            for c in calculated
        },
    }, inplace=True)

    away.rename(columns={
        "team_id": "away_team_id",
        **{
            c: f"away_{c}"
            for c in calculated
        },
    }, inplace=True)

    model = home[
        [
            "game_id",
            "game_date",
            "season_start_year",
            "home_team_id",
            "opponent_id",
            "home_win",
        ]
        + [f"home_{c}" for c in calculated]
    ].merge(
        away[
            ["game_id", "away_team_id", "opponent_id"]
            + [f"away_{c}" for c in calculated]
        ],
        on="game_id",
        how="inner",
        validate="one_to_one",
        suffixes=("_home_check", "_away_check"),
    )

    # Confirm each opponent is the other team.
    correct_opponents = (
        (
            model["opponent_id_home_check"]
            == model["away_team_id"]
        )
        & (
            model["opponent_id_away_check"]
            == model["home_team_id"]
        )
    )

    if not correct_opponents.all():
        raise ValueError(
            "Home/away opponent IDs disagree."
        )

    model.drop(columns=[
        "opponent_id_home_check",
        "opponent_id_away_check",
    ], inplace=True)

    # Team differences are useful for models:
    # e.g. home rolling margin - away rolling margin.
    for metric in calculated:

        if metric == "back_to_back":
            continue

        if pd.api.types.is_numeric_dtype(
            model[f"home_{metric}"]
        ):
            model[f"diff_{metric}"] = (
                model[f"home_{metric}"]
                - model[f"away_{metric}"]
            )

    # ==========================================
    # 9. ADD PREGAME ELO
    # ==========================================

    print("Joining pregame Elo ratings...")

    elo = con.execute("""
        SELECT
            game_id,
            home_elo_pre,
            away_elo_pre,
            elo_difference_pre,
            home_win_probability
                AS elo_home_win_probability
        FROM elo_game_predictions
    """).df()

    model = model.merge(
        elo,
        on="game_id",
        how="left",
        validate="one_to_one",
    )

    if model["home_elo_pre"].isna().any():
        raise ValueError(
            "Missing Elo predictions for some games."
        )

    if len(model) != df["game_id"].nunique():
        raise ValueError(
            "Expected exactly one model row per game."
        )

    # ==========================================
    # 10. SAVE TO DUCKDB
    # ==========================================

    con.register("feature_source", model)

    con.execute("""
        CREATE OR REPLACE TABLE model_features_v1 AS
        SELECT *
        FROM feature_source
    """)

    print("\n=== MODEL FEATURES V1 ===")
    print(f"Games: {len(model):,}")
    print(f"Columns: {len(model.columns):,}")
    print(
        "First season:",
        model["season_start_year"].min()
    )
    print(
        "Last season:",
        model["season_start_year"].max()
    )

    print(
        "Games with no prior home-team season history:",
        (model["home_games_played_pre"] == 0).sum()
    )

    print("\nCreated table: model_features_v1")
    print(
        "2025-26 remains reserved for final model testing."
    )

finally:
    con.close()
