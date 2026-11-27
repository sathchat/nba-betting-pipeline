
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "nba.duckdb"

START_SEASON = 2015
GROUP = ["team_id", "season_start_year"]
KEYS = ["game_id", "team_id"]

WINDOWS = [3, 7, 15, 30]

# Adjusted standard-deviation floors prevent
# nearly constant histories from producing
# excessively large shift scores.
SHIFT_SETTINGS = {
    "minutes_top3_share_proxy": 0.02,
    "effective_rotation_proxy": 0.40,
    "players_used": 0.75,
}

SHIFT_THRESHOLD = 2.0

def q(name):
    return '"' + name.replace('"', '""') + '"'


def save_table(con, name, frame):
    con.register("_incoming_v4", frame)
    try:
        con.execute(
            f"CREATE OR REPLACE TABLE {name} "
            "AS SELECT * FROM _incoming_v4"
        )
    finally:
        con.unregister("_incoming_v4")


con = duckdb.connect(str(DB))

try:
    print("\n=== BUILDING STRUCTURAL CHANGE FEATURES ===")

    # ==========================================
    # 1. COMPLETED TEAM-GAME SCHEDULE
    # ==========================================

    games = con.execute("""
        SELECT
            CAST(game_id AS VARCHAR) AS game_id,
            team_id,
            season_start_year,
            CAST(game_date AS DATE) AS game_date

        FROM regular_season_team_games_corrected

        WHERE season_start_year >= ?
    """, [START_SEASON]).df()

    games["game_date"] = pd.to_datetime(
        games["game_date"]
    )

    games = games.sort_values(
        GROUP + ["game_date", "game_id"]
    ).reset_index(drop=True)

    if games.duplicated(KEYS).any():
        raise ValueError("Duplicate team-games.")

    if games.duplicated(
        GROUP + ["game_date"]
    ).any():
        raise ValueError(
            "Same-day team games require special handling."
        )

    games["team_game_number"] = (
        games.groupby(GROUP).cumcount() + 1
    )

    print(f"Team-games: {len(games):,}")

    # ==========================================
    # 2. WORKLOAD DISTRIBUTION
    # ==========================================

    print("1. Calculating workload structure...")

    players = con.execute("""
        SELECT
            CAST(game_id AS VARCHAR) AS game_id,
            team_id,
            CAST(player_id AS VARCHAR) AS player_id,
            TRY_CAST(
                minutes_rank_value AS DOUBLE
            ) AS minutes_proxy

        FROM v4_player_game_stats

        WHERE minutes_rank_value > 0
    """).df()

    if players.duplicated(
        ["game_id", "team_id", "player_id"]
    ).any():
        raise ValueError("Duplicate player-games.")

    players["minutes_squared"] = (
        players["minutes_proxy"] ** 2
    )

    players["played_10plus"] = (
        players["minutes_proxy"] >= 10
    ).astype(int)

    players["played_20plus"] = (
        players["minutes_proxy"] >= 20
    ).astype(int)

    totals = (
        players.groupby(KEYS, as_index=False)
        .agg(
            players_used=("player_id", "nunique"),
            players_10plus_proxy=(
                "played_10plus", "sum"
            ),
            players_20plus_proxy=(
                "played_20plus", "sum"
            ),
            minutes_sum_proxy=(
                "minutes_proxy", "sum"
            ),
            minutes_squared_sum=(
                "minutes_squared", "sum"
            ),
        )
    )

    top = con.execute("""
        SELECT
            CAST(game_id AS VARCHAR) AS game_id,
            team_id,

            MAX(
                CASE WHEN player_rank = 1
                THEN minutes_rank_value END
            ) AS top1_minutes_proxy,

            SUM(
                CASE WHEN player_rank <= 3
                THEN minutes_rank_value END
            ) AS top3_minutes_proxy,

            SUM(minutes_rank_value)
                AS top5_minutes_proxy

        FROM v4_dual_ranked_players

        WHERE ranking_method = 'minutes'

        GROUP BY 1, 2
    """).df()

    games = games.merge(
        totals,
        on=KEYS,
        how="left",
        validate="one_to_one",
    ).merge(
        top,
        on=KEYS,
        how="left",
        validate="one_to_one",
    )

    denominator = (
        games["minutes_sum_proxy"]
        .replace(0, np.nan)
    )

    for n in [1, 3, 5]:
        games[f"minutes_top{n}_share_proxy"] = (
            games[f"top{n}_minutes_proxy"]
            / denominator
        )

    games["effective_rotation_proxy"] = (
        denominator ** 2
        / games["minutes_squared_sum"].replace(
            0, np.nan
        )
    )

    count = games["players_used"].replace(
        0, np.nan
    )

    mean_minutes = denominator / count

    variance = (
        games["minutes_squared_sum"] / count
        - mean_minutes ** 2
    ).clip(lower=0)

    games["minutes_distribution_cv_proxy"] = (
        np.sqrt(variance)
        / mean_minutes.replace(0, np.nan)
    )

    # Fewer than five positive-minute players
    # indicates incomplete rotation coverage.
    valid = games["players_used"] >= 5

    workload_metrics = [
        "players_used",
        "players_10plus_proxy",
        "players_20plus_proxy",
        "minutes_top1_share_proxy",
        "minutes_top3_share_proxy",
        "minutes_top5_share_proxy",
        "effective_rotation_proxy",
        "minutes_distribution_cv_proxy",
    ]

    games.loc[
        ~valid, workload_metrics
    ] = np.nan

    # ==========================================
    # 3. PERSONNEL CONTINUITY
    # ==========================================

    print("2. Measuring top-five personnel turnover...")

    rankings = con.execute("""
        SELECT
            CAST(game_id AS VARCHAR) AS game_id,
            team_id,
            ranking_method,
            CAST(player_id AS VARCHAR) AS player_id

        FROM v4_dual_ranked_players

        WHERE player_rank <= 5
    """).df()

    for method in ["minutes", "impact"]:

        subset = rankings.loc[
            rankings["ranking_method"] == method
        ]

        rosters = (
            subset.groupby(KEYS)["player_id"]
            .agg(lambda s: frozenset(s))
            .reset_index(name="roster")
        )

        roster_col = f"_{method}_roster"

        games = games.merge(
            rosters.rename(
                columns={"roster": roster_col}
            ),
            on=KEYS,
            how="left",
            validate="one_to_one",
        )

        previous = (
            games.groupby(GROUP)[roster_col]
            .shift(1)
        )

        retained = []

        for current, past in zip(
            games[roster_col], previous
        ):
            if (
                isinstance(current, frozenset)
                and isinstance(past, frozenset)
                and len(current) == 5
                and len(past) == 5
            ):
                retained.append(
                    len(current.intersection(past))
                )
            else:
                retained.append(np.nan)

        games[
            f"{method}_top5_retained"
        ] = retained

        games.drop(
            columns=[roster_col],
            inplace=True,
        )

    games["minutes_top5_newcomers"] = (
        5 - games["minutes_top5_retained"]
    )

    games["impact_top5_newcomers"] = (
        5 - games["impact_top5_retained"]
    )

    raw_metrics = workload_metrics + [
        "minutes_top5_retained",
        "impact_top5_retained",
        "minutes_top5_newcomers",
        "impact_top5_newcomers",
    ]

    # ==========================================
    # 4. DETECT HISTORICAL CHANGE EVENTS
    # ==========================================

    print("3. Detecting unusual structural changes...")

    for metric, floor in SHIFT_SETTINGS.items():

        grouped = games.groupby(GROUP)[metric]

        baseline_mean = grouped.transform(
            lambda s: s.shift(1).rolling(
                15, min_periods=7
            ).mean()
        )

        baseline_std = grouped.transform(
            lambda s: s.shift(1).rolling(
                15, min_periods=7
            ).std()
        )

        # This is an adjusted deviation score,
        # NOT a formal statistical-test z-score.
        adjusted_std = np.maximum(
            baseline_std.fillna(0),
            floor,
        )

        score = (
            games[metric] - baseline_mean
        ) / adjusted_std

        score = score.where(
            baseline_mean.notna()
        )

        short = metric.replace(
            "_proxy", ""
        )

        score_name = f"{short}_shift_score"
        flag_name = f"{short}_shift_flag"

        games[score_name] = score

        games[flag_name] = (
            score.abs() >= SHIFT_THRESHOLD
        ).astype(float).where(
            score.notna()
        )

    # Personnel changes use exact player IDs
    # and do not depend on minute interpretation.
    for method in ["minutes", "impact"]:

        retained_col = f"{method}_top5_retained"

        games[
            f"{method}_personnel_shift_flag"
        ] = (
            games[retained_col] <= 2
        ).astype(float).where(
            games[retained_col].notna()
        )

    # Overall workload/rotation change:
    # use workload, rotation size and personnel.
    # Impact-ranking fluctuations are retained
    # separately because they can be noisy.
    combined = [
        "minutes_top3_share_shift_flag",
        "effective_rotation_shift_flag",
        "players_used_shift_flag",
        "minutes_personnel_shift_flag",
    ]

    flags = games[combined]

    games["structural_change_flag"] = np.where(
        flags.eq(1).any(axis=1),
        1.0,
        np.where(
            flags.notna().all(axis=1),
            0.0,
            np.nan,
        ),
    )

    # Completed-game values are stored separately
    # from pregame model features.
    completed_cols = (
        KEYS
        + ["season_start_year", "game_date"]
        + ["team_game_number"]
        + raw_metrics
    )

    event_cols = (
        [
            c for c in games.columns
            if c.endswith("_shift_score")
            or c.endswith("_shift_flag")
        ]
        + ["structural_change_flag"]
    )

    save_table(
        con,
        "v4_structural_completed",
        games[completed_cols],
    )

    save_table(
        con,
        "v4_structural_change_events",
        games[
            completed_cols[:4] + event_cols
        ],
    )

    # ==========================================
    # 5. GENERATE STRICTLY PREGAME FEATURES
    # ==========================================

    print("4. Building lagged and rolling features...")

    features = {
        "game_id": games["game_id"],
        "team_id": games["team_id"],
        "season_start_year":
            games["season_start_year"],
        "game_date": games["game_date"],
    }

    # The upcoming game's raw statistics
    # are never directly used.
    for metric in raw_metrics:

        grouped = games.groupby(GROUP)[metric]

        features[
            f"struct_{metric}_lag1"
        ] = grouped.shift(1)

        features[
            f"struct_{metric}_delta_last"
        ] = (
            grouped.shift(1)
            - grouped.shift(2)
        )

        for window in WINDOWS:

            features[
                f"struct_{metric}_roll{window}_mean"
            ] = grouped.transform(
                lambda s, w=window:
                    s.shift(1).rolling(
                        w, min_periods=1
                    ).mean()
            )

        for window in [7, 15]:

            features[
                f"struct_{metric}_roll{window}_median"
            ] = grouped.transform(
                lambda s, w=window:
                    s.shift(1).rolling(
                        w, min_periods=1
                    ).median()
            )

            features[
                f"struct_{metric}_roll{window}_std"
            ] = grouped.transform(
                lambda s, w=window:
                    s.shift(1).rolling(
                        w, min_periods=2
                    ).std()
            )

    # The shift itself happened in a completed
    # historical game. Only its lagged value
    # can become a current-game predictor.
    event_features = sorted(set(event_cols))

    for event in event_features:

        grouped = games.groupby(GROUP)[event]

        features[
            f"struct_{event}_lag1"
        ] = grouped.shift(1)

        if event.endswith("_flag"):

            features[
                f"struct_{event}_roll7_rate"
            ] = grouped.transform(
                lambda s:
                    s.shift(1).rolling(
                        7, min_periods=1
                    ).mean()
            )

            # For each team, find the last
            # completed game triggering the flag.
            event_game_number = (
                games["team_game_number"]
                .where(games[event].eq(1))
            )

            prior_event_game = (
                event_game_number.groupby(
                    [
                        games["team_id"],
                        games["season_start_year"],
                    ]
                ).transform(
                    lambda s: s.ffill().shift(1)
                )
            )

            features[
                f"struct_{event}_games_since"
            ] = (
                games["team_game_number"]
                - prior_event_game
            )

    pregame = pd.DataFrame(features)

    feature_cols = [
        c for c in pregame.columns
        if c.startswith("struct_")
    ]

    save_table(
        con,
        "v4_structural_pregame",
        pregame,
    )

    # ==========================================
    # 6. VALIDATE LEAKAGE AND GAME COUNTS
    # ==========================================

    print("\n=== STRUCTURAL FEATURE VALIDATION ===")

    if pregame.duplicated(KEYS).any():
        raise ValueError(
            "Duplicate pregame team-game features."
        )

    openers = games["team_game_number"] == 1

    nonmissing_opener_values = (
        pregame.loc[
            openers, feature_cols
        ]
        .notna()
        .sum()
        .sum()
    )

    if nonmissing_opener_values:
        raise ValueError(
            "Season opener contains current-season "
            "structural history!"
        )

    print("Season-opener leakage: 0")
    print(f"Team-games: {len(pregame):,}")
    print(
        f"New structural features per team: "
        f"{len(feature_cols):,}"
    )

    # ==========================================
    # 7. JOIN HOME AND AWAY TO EXISTING V4
    # ==========================================

    print("5. Joining structural features to V4...")

    expressions = []

    for col in feature_cols:

        expressions.append(
            f"h.{q(col)} AS {q('home_' + col)}"
        )

        expressions.append(
            f"a.{q(col)} AS {q('away_' + col)}"
        )

        expressions.append(
            f"(h.{q(col)} - a.{q(col)}) "
            f"AS {q('diff_' + col)}"
        )

    additions = ",\n".join(expressions)

    con.execute(f"""
        CREATE OR REPLACE TABLE
            model_features_v4_structural AS

        SELECT
            v4.*,
            {additions}

        FROM model_features_v4_ranked v4

        LEFT JOIN v4_structural_pregame h
          ON CAST(v4.game_id AS VARCHAR) = h.game_id
         AND v4.home_team_id = h.team_id

        LEFT JOIN v4_structural_pregame a
          ON CAST(v4.game_id AS VARCHAR) = a.game_id
         AND v4.away_team_id = a.team_id
    """)

    result = con.execute("""
        SELECT
            COUNT(*) AS rows,
            COUNT(DISTINCT game_id) AS games
        FROM model_features_v4_structural
    """).fetchone()

    original_rows = con.execute("""
        SELECT COUNT(*)
        FROM model_features_v4_ranked
    """).fetchone()[0]

    if (
        result[0] != original_rows
        or result[1] != original_rows
    ):
        raise ValueError(
            "Game count changed during structural join."
        )

    columns = len(
        con.execute(
            "DESCRIBE model_features_v4_structural"
        ).fetchall()
    )

    print(f"\nGames: {result[0]:,}")
    print(f"Unique games: {result[1]:,}")
    print(f"Total model columns: {columns:,}")

    print("\n=== RECENT-SEASON FEATURE COVERAGE ===")

    coverage = con.execute("""
        SELECT
            season_start_year,
            COUNT(*) AS games,

            ROUND(
                100.0 * COUNT(
                    home_struct_minutes_top3_share_proxy_lag1
                ) / COUNT(*), 1
            ) AS workload_pct,

            ROUND(
                100.0 * COUNT(
                    home_struct_minutes_top5_retained_lag1
                ) / COUNT(*), 1
            ) AS personnel_pct,

            ROUND(
                100.0 * COUNT(
                    home_struct_structural_change_flag_lag1
                ) / COUNT(*), 1
            ) AS change_flag_pct

        FROM model_features_v4_structural

        WHERE season_start_year BETWEEN 2019 AND 2025

        GROUP BY season_start_year
        ORDER BY season_start_year
    """).df()

    print(
        coverage.to_string(index=False)
    )

    print("\n=== KINGS VS SUNS PREGAME EXAMPLE ===")

    example = con.execute("""
        SELECT
            game_id,

            home_struct_minutes_top3_share_proxy_lag1,
            away_struct_minutes_top3_share_proxy_lag1,

            home_struct_minutes_top5_retained_lag1,
            away_struct_minutes_top5_retained_lag1,

            home_struct_players_used_lag1,
            away_struct_players_used_lag1,

            home_struct_structural_change_flag_lag1,
            away_struct_structural_change_flag_lag1,

            home_struct_structural_change_flag_games_since,
            away_struct_structural_change_flag_games_since

        FROM model_features_v4_structural

        WHERE game_id = '22401200'
    """).df()

    print(
        example.to_string(index=False)
    )

    print("\nCreated:")
    print("  v4_structural_completed")
    print("  v4_structural_change_events")
    print("  v4_structural_pregame")
    print("  model_features_v4_structural")

    print("\nStructural change features completed!")
    print(
        "Minute-based values remain provisional proxies."
    )
    print(
        "2025-26 remains reserved for final evaluation."
    )

finally:
    con.close()
