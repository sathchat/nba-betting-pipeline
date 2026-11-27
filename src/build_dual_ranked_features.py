
from pathlib import Path

import duckdb

# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "nba.duckdb"

START_SEASON = 2015
WINDOWS = [3, 7, 15, 30]

RANKING_METHODS = ["minutes", "impact"]

# Every metric is preserved separately for
# each of the five ranked players.
METRIC_GROUPS = {
    "workload": [
        "minutes_rank_value",
        "game_score",
    ],

    "production": [
        "points",
        "assists",
        "turnovers",
        "plus_minus",
    ],

    "defense_rebounding": [
        "rebounds",
        "offensive_rebounds",
        "defensive_rebounds",
        "steals",
        "blocks",
        "personal_fouls",
    ],

    "shooting": [
        "field_goals_made",
        "field_goals_attempted",
        "field_goal_pct",
        "threes_made",
        "threes_attempted",
        "three_point_pct",
        "free_throws_made",
        "free_throws_attempted",
        "free_throw_pct",
    ],
}

KEYS = [
    "game_id",
    "team_id",
    "season_start_year",
    "game_date",
    "ranking_method",
    "player_rank",
]


def quote(name):
    return '"' + name.replace('"', '""') + '"'


def column_names(con, table):
    return {
        row[1]
        for row in con.execute(
            f"PRAGMA table_info('{table}')"
        ).fetchall()
    }


con = duckdb.connect(str(DB))

try:
    print("\n=== BUILDING DUAL-RANKED PREGAME FEATURES ===")

    # ==========================================
    # 2. VALIDATE SOURCE
    # ==========================================

    source = "v4_dual_ranked_players"
    available = column_names(con, source)

    all_metrics = [
        metric
        for group in METRIC_GROUPS.values()
        for metric in group
    ]

    required = set(KEYS + ["player_id"] + all_metrics)

    missing = required - available

    if missing:
        raise ValueError(
            f"Missing source columns: {sorted(missing)}"
        )

    print(f"Metrics: {len(all_metrics)}")
    print("Rankings:", ", ".join(RANKING_METHODS))
    print("Ranks: 1 through 5")
    print("Windows:", WINDOWS)

    # ==========================================
    # 3. COMPLETE TEAM-GAME / RANK SKELETON
    # ==========================================

    # Important:
    # We include every completed team-game,
    # even if its player box score is missing.
    #
    # Otherwise, a rolling 7-game window could
    # silently skip games with missing data.

    print("\n1. Building complete ranking skeleton...")

    metric_select = ",\n            ".join(
        f"r.{quote(metric)} AS {quote(metric)}"
        for metric in all_metrics
    )

    con.execute(f"""
        CREATE OR REPLACE TABLE
            v4_ranked_pregame_base AS

        WITH schedule AS (
            SELECT
                CAST(game_id AS VARCHAR) AS game_id,
                team_id,
                season_start_year,
                CAST(game_date AS DATE) AS game_date
            FROM regular_season_team_games_corrected
            WHERE season_start_year >= {START_SEASON}
        ),

        ranking_methods AS (
            SELECT *
            FROM (
                VALUES ('minutes'), ('impact')
            ) AS t(ranking_method)
        ),

        ranks AS (
            SELECT *
            FROM (
                VALUES (1), (2), (3), (4), (5)
            ) AS t(player_rank)
        )

        SELECT
            s.game_id,
            s.team_id,
            s.season_start_year,
            s.game_date,
            m.ranking_method,
            k.player_rank,

            r.player_id,
            r.first_name,
            r.last_name,

            {metric_select}

        FROM schedule s

        CROSS JOIN ranking_methods m
        CROSS JOIN ranks k

        LEFT JOIN v4_dual_ranked_players r
          ON s.game_id = CAST(r.game_id AS VARCHAR)
         AND s.team_id = r.team_id
         AND m.ranking_method = r.ranking_method
         AND k.player_rank = r.player_rank
    """)

    base_count = con.execute("""
        SELECT COUNT(*)
        FROM v4_ranked_pregame_base
    """).fetchone()[0]

    incomplete_slots = con.execute("""
        SELECT COUNT(*)
        FROM v4_ranked_pregame_base
        WHERE player_id IS NULL
    """).fetchone()[0]

    print(f"Ranking slots: {base_count:,}")
    print(f"Missing player slots: {incomplete_slots:,}")

    # ==========================================
    # 4. CREATE ROLLING FEATURES BY FAMILY
    # ==========================================

    print("\n2. Calculating lagged/rolling statistics...")

    order_clause = """
        PARTITION BY
            team_id,
            season_start_year,
            ranking_method,
            player_rank

        ORDER BY game_date, game_id
    """

    results = []

    for group_name, metrics in METRIC_GROUPS.items():

        print(f"\nProcessing: {group_name}")

        expressions = []

        for metric in metrics:

            m = quote(metric)

            # Previous completed team-game's
            # player occupying this same rank.
            expressions.append(
                f"""
                LAG({m}, 1)
                OVER ({order_clause})
                AS {quote(metric + '_lag1')}
                """
            )

            for window in WINDOWS:

                frame = (
                    f"{order_clause} "
                    f"ROWS BETWEEN {window} PRECEDING "
                    "AND 1 PRECEDING"
                )

                functions = {
                    "mean": "AVG",
                    "median": "MEDIAN",
                    "std": "STDDEV_SAMP",
                    "min": "MIN",
                    "max": "MAX",
                    "count": "COUNT",
                }

                for suffix, function in functions.items():

                    output_name = (
                        f"{metric}_roll{window}_{suffix}"
                    )

                    expressions.append(
                        f"""
                        {function}({m})
                        OVER ({frame})
                        AS {quote(output_name)}
                        """
                    )

        key_sql = ",\n            ".join(
            quote(key) for key in KEYS
        )

        feature_sql = ",\n            ".join(expressions)

        table_name = (
            f"v4_pregame_rank_{group_name}"
        )

        con.execute(f"""
            CREATE OR REPLACE TABLE
                {table_name} AS

            SELECT
                {key_sql},
                {feature_sql}

            FROM v4_ranked_pregame_base
        """)

        rows = con.execute(f"""
            SELECT COUNT(*)
            FROM {table_name}
        """).fetchone()[0]

        feature_count = len(
            column_names(con, table_name)
        ) - len(KEYS)

        if rows != base_count:
            raise ValueError(
                f"Row mismatch in {table_name}"
            )

        results.append(
            (table_name, rows, feature_count)
        )

        print(f"Rows: {rows:,}")
        print(f"Feature columns: {feature_count:,}")

    # ==========================================
    # 5. OVERLAP BETWEEN THE TWO TOP-FIVE LISTS
    # ==========================================

    # This tracks how many of the five
    # highest-minute players were also among
    # the five highest-Game-Score players.
    #
    # Null means the ranking data were incomplete.

    print("\n3. Calculating ranking overlap...")

    con.execute(f"""
        CREATE OR REPLACE TABLE
            v4_rank_overlap_completed AS

        WITH schedule AS (
            SELECT
                CAST(game_id AS VARCHAR) AS game_id,
                team_id,
                season_start_year,
                CAST(game_date AS DATE) AS game_date

            FROM regular_season_team_games_corrected
            WHERE season_start_year >= {START_SEASON}
        ),

        minutes_ranked AS (
            SELECT
                CAST(game_id AS VARCHAR) AS game_id,
                team_id,
                player_id

            FROM v4_dual_ranked_players
            WHERE ranking_method = 'minutes'
        ),

        impact_ranked AS (
            SELECT
                CAST(game_id AS VARCHAR) AS game_id,
                team_id,
                player_id

            FROM v4_dual_ranked_players
            WHERE ranking_method = 'impact'
        ),

        impact_count AS (
            SELECT
                game_id,
                team_id,
                COUNT(*) AS n

            FROM impact_ranked
            GROUP BY 1, 2
        )

        SELECT
            s.game_id,
            s.team_id,
            s.season_start_year,
            s.game_date,

            CASE
                WHEN COUNT(DISTINCT m.player_id) = 5
                 AND MAX(ic.n) = 5

                THEN COUNT(DISTINCT i.player_id)

                ELSE NULL
            END AS top5_rank_overlap

        FROM schedule s

        LEFT JOIN minutes_ranked m
          ON s.game_id = m.game_id
         AND s.team_id = m.team_id

        LEFT JOIN impact_ranked i
          ON m.game_id = i.game_id
         AND m.team_id = i.team_id
         AND m.player_id = i.player_id

        LEFT JOIN impact_count ic
          ON s.game_id = ic.game_id
         AND s.team_id = ic.team_id

        GROUP BY 1, 2, 3, 4
    """)

    con.execute("""
        CREATE OR REPLACE TABLE
            v4_pregame_rank_overlap AS

        SELECT
            game_id,
            team_id,
            season_start_year,
            game_date,

            LAG(top5_rank_overlap)
            OVER (
                PARTITION BY team_id, season_start_year
                ORDER BY game_date, game_id
            ) AS overlap_lag1,

            AVG(top5_rank_overlap)
            OVER (
                PARTITION BY team_id, season_start_year
                ORDER BY game_date, game_id
                ROWS BETWEEN 3 PRECEDING
                AND 1 PRECEDING
            ) AS overlap_roll3_mean,

            AVG(top5_rank_overlap)
            OVER (
                PARTITION BY team_id, season_start_year
                ORDER BY game_date, game_id
                ROWS BETWEEN 7 PRECEDING
                AND 1 PRECEDING
            ) AS overlap_roll7_mean,

            STDDEV_SAMP(top5_rank_overlap)
            OVER (
                PARTITION BY team_id, season_start_year
                ORDER BY game_date, game_id
                ROWS BETWEEN 7 PRECEDING
                AND 1 PRECEDING
            ) AS overlap_roll7_std,

            AVG(top5_rank_overlap)
            OVER (
                PARTITION BY team_id, season_start_year
                ORDER BY game_date, game_id
                ROWS BETWEEN 15 PRECEDING
                AND 1 PRECEDING
            ) AS overlap_roll15_mean,

            AVG(top5_rank_overlap)
            OVER (
                PARTITION BY team_id, season_start_year
                ORDER BY game_date, game_id
                ROWS BETWEEN 30 PRECEDING
                AND 1 PRECEDING
            ) AS overlap_roll30_mean

        FROM v4_rank_overlap_completed
    """)

    # ==========================================
    # 6. VALIDATION
    # ==========================================

    print("\n=== VALIDATION ===")

    duplicates = con.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT
                game_id,
                team_id,
                ranking_method,
                player_rank,
                COUNT(*) AS n

            FROM v4_ranked_pregame_base

            GROUP BY 1, 2, 3, 4
            HAVING COUNT(*) > 1
        )
    """).fetchone()[0]

    if duplicates:
        raise ValueError(
            f"Duplicate ranking positions: {duplicates}"
        )

    print("Duplicate ranking positions: 0")

    # No season opener should have any
    # previous-game ranked statistics.
    opener_leakage = con.execute("""
        WITH numbered AS (
            SELECT
                game_id,
                team_id,
                season_start_year,
                ranking_method,
                player_rank,

                ROW_NUMBER() OVER (
                    PARTITION BY
                        team_id,
                        season_start_year,
                        ranking_method,
                        player_rank
                    ORDER BY game_date, game_id
                ) AS game_number

            FROM v4_ranked_pregame_base
        )

        SELECT COUNT(*)

        FROM numbered n

        JOIN v4_pregame_rank_production p
          ON n.game_id = p.game_id
         AND n.team_id = p.team_id
         AND n.ranking_method = p.ranking_method
         AND n.player_rank = p.player_rank

        WHERE n.game_number = 1
          AND (
              p.points_lag1 IS NOT NULL
              OR p.points_roll3_mean IS NOT NULL
              OR p.points_roll7_mean IS NOT NULL
          )
    """).fetchone()[0]

    if opener_leakage:
        raise ValueError(
            "Season-opener leakage detected!"
        )

    print("Season-opener leakage: 0")

    # Ensure we're NOT presenting the current
    # game's rank-1 output as a pregame feature.
    print("\n=== EXAMPLE PREGAME RANKED FEATURES ===")

    example = con.execute("""
        SELECT
            ranking_method,
            player_rank,
            ROUND(points_lag1, 2) AS last_game_points,
            ROUND(points_roll3_mean, 2)
                AS previous_3_avg_points,
            ROUND(points_roll7_mean, 2)
                AS previous_7_avg_points,
            ROUND(points_roll7_std, 2)
                AS previous_7_std_points

        FROM v4_pregame_rank_production

        WHERE game_id = '22401200'
          AND team_id = 1610612758

        ORDER BY ranking_method, player_rank
    """).df()

    print(example.to_string(index=False))

    print("\n=== CREATED TABLES ===")

    print("v4_ranked_pregame_base")

    for name, rows, features in results:
        print(
            f"{name}: "
            f"{rows:,} rows, "
            f"{features:,} features"
        )

    print("v4_rank_overlap_completed")
    print("v4_pregame_rank_overlap")

    total_features = sum(
        features for _, _, features in results
    )

    print(
        "\nTotal statistical feature columns "
        f"per ranking slot: {total_features:,}"
    )

    print(
        "Each feature is calculated separately "
        "for both ranking methods and ranks 1-5."
    )

    print(
        "\nAll rolling windows exclude the "
        "current game."
    )

    print(
        "2025-26 remains reserved for "
        "final model evaluation."
    )

    print("\nDual-ranked pregame features complete!")

finally:
    con.close()
