
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "nba.duckdb"

# Candidate windows, not optimized settings.
WINDOWS = (3, 7, 15, 30)

con = duckdb.connect(str(DB_PATH))

try:
    print("\nBuilding pregame player features...")

    # ==========================================
    # 1. LOAD HISTORICAL TEAM-GAME PERFORMANCE
    # ==========================================

    team = con.execute("""
        SELECT
            t.game_id,
            t.game_date,
            t.season_start_year,
            t.team_id,
            t.is_home,
            t.top5_core_complete,
            t.top5_points,
            t.top5_assists,
            t.top5_rebounds,
            t.top5_turnovers,
            t.top5_scoring_share,
            t.top_scorer_points,
            g.points AS team_points
        FROM top5_team_games t
        JOIN regular_season_team_games_corrected g
          ON t.game_id = g.game_id
         AND t.team_id = g.team_id
    """).df()

    players = con.execute("""
        SELECT
            game_id,
            team_id,
            player_id,
            minutes_rank,
            points
        FROM player_game_top5
    """).df()

    team["game_date"] = pd.to_datetime(team["game_date"])

    # ==========================================
    # 2. ADD INDIVIDUAL MINUTES-RANK POSITIONS
    # ==========================================

    print("Adding ranked player performances...")

    rank_points = players.pivot(
        index=["game_id", "team_id"],
        columns="minutes_rank",
        values="points"
    )

    rank_points = rank_points.rename(
        columns={
            i: f"rank{i}_points"
            for i in range(1, 6)
        }
    ).reset_index()

    team = team.merge(
        rank_points,
        on=["game_id", "team_id"],
        how="left",
        validate="one_to_one"
    )

    # Historical top-five player ID sets.
    rosters = (
        players.groupby(["game_id", "team_id"])["player_id"]
        .agg(lambda x: frozenset(x.dropna()))
        .to_dict()
    )

    team["top5_roster"] = [
        rosters.get((game_id, team_id))
        for game_id, team_id in zip(
            team["game_id"], team["team_id"]
        )
    ]

    # Bench scoring is only valid when both the
    # team score and top-five player scoring agree.
    team["bench_points"] = (
        team["team_points"] - team["top5_points"]
    )

    negative_bench = (
        team["bench_points"].notna()
        & (team["bench_points"] < 0)
    )

    print(
        "Games with negative derived bench points:",
        int(negative_bench.sum())
    )

    # Do not invent or clamp invalid statistics.
    team.loc[negative_bench, "bench_points"] = np.nan

    # ==========================================
    # 3. CALCULATE HISTORICAL ROTATION CONTINUITY
    # ==========================================

    print("Calculating rotation continuity...")

    keys = ["team_id", "season_start_year"]

    team = team.sort_values(
        keys + ["game_date", "game_id"]
    ).reset_index(drop=True)

    grouped = team.groupby(keys, sort=False)

    team["prior_top5_roster"] = (
        grouped["top5_roster"].shift(1)
    )

    def rotation_overlap(current, previous):
        if (
            isinstance(current, frozenset)
            and isinstance(previous, frozenset)
            and len(current) == 5
            and len(previous) == 5
        ):
            return float(len(current & previous))

        return np.nan

    team["rotation_overlap_last_two"] = [
        rotation_overlap(a, b)
        for a, b in zip(
            team["top5_roster"],
            team["prior_top5_roster"]
        )
    ]

    # This measures continuity across the latest
    # two COMPLETED team games.
    # Its value is joined only to future dates.

    # ==========================================
    # 4. CONFIGURE THE PERFORMANCE FEATURES
    # ==========================================

    aggregate_metrics = [
        "top5_points",
        "top5_assists",
        "top5_rebounds",
        "top5_turnovers",
        "top5_scoring_share",
        "top_scorer_points",
        "bench_points",
        "rotation_overlap_last_two",
    ]

    ranked_metrics = [
        f"rank{i}_points"
        for i in range(1, 6)
    ]

    metrics = aggregate_metrics + ranked_metrics

    # Missing/incomplete rotations must never
    # count as zero player production.
    for metric in metrics:
        team[metric] = team[metric].where(
            team["top5_core_complete"]
        )

    # ==========================================
    # 5. GENERATE HISTORICAL ROLLING FEATURES
    # ==========================================

    print("Calculating lagged and rolling statistics...")

    feature_columns = []

    # The values on a history row describe a
    # COMPLETED game. We'll attach them only
    # to games on a strictly later date.
    for metric in metrics:

        lag_name = f"{metric}_lag1"

        team[lag_name] = team[metric]
        feature_columns.append(lag_name)

        for window in WINDOWS:

            # Fewer ranked-player rolling features
            # for now, to control feature growth.
            if (
                metric in ranked_metrics
                and window not in (7, 15)
            ):
                continue

            column = f"{metric}_roll{window}"

            team[column] = grouped[metric].transform(
                lambda x, w=window: x.rolling(
                    window=w,
                    min_periods=1
                ).mean()
            )

            feature_columns.append(column)

    # Track how much usable history contributed
    # to each rolling window.
    team["top5_valid_numeric"] = (
        team["top5_core_complete"].astype(int)
    )

    for window in WINDOWS:
        column = f"top5_valid_games_roll{window}"

        team[column] = grouped[
            "top5_valid_numeric"
        ].transform(
            lambda x, w=window: x.rolling(
                window=w,
                min_periods=1
            ).sum()
        )

        feature_columns.append(column)

    team["top5_history_games"] = (
        grouped.cumcount() + 1
    )

    feature_columns.append("top5_history_games")

    # ==========================================
    # 6. JOIN ONLY STRICTLY EARLIER HISTORY
    # ==========================================

    print("Constructing pregame features...")

    current_games = team[[
        "game_id",
        "game_date",
        "season_start_year",
        "team_id",
        "is_home",
    ]].copy()

    snapshots = team[
        [
            "team_id",
            "season_start_year",
            "game_date",
        ] + feature_columns
    ].rename(
        columns={"game_date": "history_date"}
    )

    # merge_asof requires global date ordering.
    current_games = current_games.sort_values(
        "game_date"
    )

    snapshots = snapshots.sort_values(
        "history_date"
    )

    pre = pd.merge_asof(
        current_games,
        snapshots,
        left_on="game_date",
        right_on="history_date",
        by=["team_id", "season_start_year"],
        direction="backward",
        allow_exact_matches=False
    )

    # Check our most important leakage condition.
    invalid_history = (
        pre["history_date"].notna()
        & (pre["history_date"] >= pre["game_date"])
    )

    if invalid_history.any():
        raise ValueError(
            "Current or future game data leaked into features."
        )

    if len(pre) != len(team):
        raise ValueError(
            "Player feature construction changed row counts."
        )

    # Missing history means zero PRIOR games,
    # not zero player production.
    count_columns = [
        "top5_history_games"
    ] + [
        f"top5_valid_games_roll{w}"
        for w in WINDOWS
    ]

    for column in count_columns:
        pre[column] = pre[column].fillna(0)

    # ==========================================
    # 7. COMBINE HOME AND AWAY FEATURES
    # ==========================================

    print("Combining home and away player features...")

    home = pre.loc[
        pre["is_home"],
        ["game_id"] + feature_columns
    ].copy()

    away = pre.loc[
        ~pre["is_home"],
        ["game_id"] + feature_columns
    ].copy()

    home.rename(
        columns={
            c: f"home_player_{c}"
            for c in feature_columns
        },
        inplace=True
    )

    away.rename(
        columns={
            c: f"away_player_{c}"
            for c in feature_columns
        },
        inplace=True
    )

    player_features = home.merge(
        away,
        on="game_id",
        validate="one_to_one"
    )

    # Home-minus-away comparisons.
    for column in feature_columns:
        player_features[
            f"diff_player_{column}"
        ] = (
            player_features[f"home_player_{column}"]
            - player_features[f"away_player_{column}"]
        )

    # ==========================================
    # 8. JOIN TO EXISTING MODEL FEATURES
    # ==========================================

    print("Joining existing V1 features...")

    v1 = con.execute("""
        SELECT *
        FROM model_features_v1
    """).df()

    model = v1.merge(
        player_features,
        on="game_id",
        how="left",
        validate="one_to_one"
    )

    if len(model) != len(v1):
        raise ValueError(
            "V2 row count differs from V1."
        )

    if model["game_id"].duplicated().any():
        raise ValueError(
            "V2 contains duplicate games."
        )

    # ==========================================
    # 9. SAVE NEW FEATURE TABLE
    # ==========================================

    con.register("model_v2_source", model)

    con.execute("""
        CREATE OR REPLACE TABLE model_features_v2 AS
        SELECT *
        FROM model_v2_source
    """)

    print("\n=== MODEL FEATURES V2 ===")
    print(f"Games: {len(model):,}")
    print(f"Total columns: {len(model.columns):,}")
    print(
        "New player feature columns:",
        len(model.columns) - len(v1.columns)
    )

    print("\n=== RECENT-SEASON FEATURE COVERAGE ===")

    for season in range(2019, 2026):
        subset = model.loc[
            model["season_start_year"] == season
        ]

        home_covered = (
            subset["home_player_top5_points_roll7"]
            .notna()
            .mean()
        )

        away_covered = (
            subset["away_player_top5_points_roll7"]
            .notna()
            .mean()
        )

        print(
            f"{season}: "
            f"Home {home_covered:.1%} | "
            f"Away {away_covered:.1%}"
        )

    print("\nCreated table: model_features_v2")
    print("Player performance features built successfully!")

finally:
    con.close()
