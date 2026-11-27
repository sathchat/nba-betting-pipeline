
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "nba.duckdb"

START_SEASON = 2015

EXPERIENCE_METRICS = [
    "career_games_observed",
    "career_minutes_proxy",
    "team_games_observed",
    "team_minutes_proxy",
    "season_games_observed",
    "season_minutes_proxy",
    "years_since_first_observed_game",
    "career_avg_minutes_proxy",
]

SUMMARY_STATS = [
    "mean",
    "median",
    "std",
    "min",
    "max",
    "range",
    "sum",
    "weighted_mean",
]

# Build all summaries in the intermediate table.
# Select a smaller subset for the wide model table.
MODEL_SUFFIXES = [
    "lag1",
    "roll3_mean",
    "roll7_mean",
    "roll7_std",
]


def q(name):
    return '"' + name.replace('"', '""') + '"'


def columns(con, table):
    return [
        row[1]
        for row in con.execute(
            f"PRAGMA table_info('{table}')"
        ).fetchall()
    ]


def row_count(con, table):
    return con.execute(
        f"SELECT COUNT(*) FROM {table}"
    ).fetchone()[0]


con = duckdb.connect(str(DB))

try:
    print("\n=== BUILDING PLAYER EXPERIENCE FEATURES ===")

    # ==========================================
    # 1. VALIDATE SOURCE SCHEMA
    # ==========================================

    clean_cols = columns(
        con, "player_games_clean"
    )

    player_id_col = next(
        (
            c for c in [
                "person_id", "personId", "player_id"
            ]
            if c in clean_cols
        ),
        None,
    )

    if player_id_col is None:
        raise ValueError("Player ID column not found.")

    # ==========================================
    # 2. HISTORICAL CAREER EXPERIENCE
    # ==========================================

    print("1. Calculating observed career histories...")

    con.execute(f"""
        CREATE OR REPLACE TABLE
            v4_player_experience_snapshots AS

        WITH history AS (
            SELECT
                CAST(p.game_id AS VARCHAR) AS game_id,
                p.team_id,
                CAST(
                    p.{q(player_id_col)} AS VARCHAR
                ) AS player_id,
                t.season_start_year,
                CAST(t.game_date AS DATE) AS game_date,
                TRY_CAST(
                    p.minutes_rank_value AS DOUBLE
                ) AS minutes_proxy

            FROM player_games_clean p

            JOIN regular_season_team_games_corrected t
              ON p.game_id = t.game_id
             AND p.team_id = t.team_id

            WHERE p.{q(player_id_col)} IS NOT NULL
              AND p.minutes_rank_value > 0
              AND NOT COALESCE(
                  t.requires_boxscore_review, FALSE
              )
        ),

        counters AS (
            SELECT
                *,

                COUNT(*) OVER (
                    PARTITION BY player_id
                    ORDER BY game_date, game_id
                    ROWS BETWEEN UNBOUNDED PRECEDING
                             AND CURRENT ROW
                ) AS career_games_observed,

                SUM(minutes_proxy) OVER (
                    PARTITION BY player_id
                    ORDER BY game_date, game_id
                    ROWS BETWEEN UNBOUNDED PRECEDING
                             AND CURRENT ROW
                ) AS career_minutes_proxy,

                COUNT(*) OVER (
                    PARTITION BY player_id, team_id
                    ORDER BY game_date, game_id
                    ROWS BETWEEN UNBOUNDED PRECEDING
                             AND CURRENT ROW
                ) AS team_games_observed,

                SUM(minutes_proxy) OVER (
                    PARTITION BY player_id, team_id
                    ORDER BY game_date, game_id
                    ROWS BETWEEN UNBOUNDED PRECEDING
                             AND CURRENT ROW
                ) AS team_minutes_proxy,

                COUNT(*) OVER (
                    PARTITION BY
                        player_id, season_start_year
                    ORDER BY game_date, game_id
                    ROWS BETWEEN UNBOUNDED PRECEDING
                             AND CURRENT ROW
                ) AS season_games_observed,

                SUM(minutes_proxy) OVER (
                    PARTITION BY
                        player_id, season_start_year
                    ORDER BY game_date, game_id
                    ROWS BETWEEN UNBOUNDED PRECEDING
                             AND CURRENT ROW
                ) AS season_minutes_proxy,

                DATE_DIFF(
                    'day',
                    MIN(game_date) OVER (
                        PARTITION BY player_id
                    ),
                    game_date
                ) / 365.25
                    AS years_since_first_observed_game

            FROM history
        )

        SELECT
            *,
            career_minutes_proxy
            / NULLIF(career_games_observed, 0)
                AS career_avg_minutes_proxy

        FROM counters
    """)

    duplicate_experience = con.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT game_id, team_id, player_id
            FROM v4_player_experience_snapshots
            GROUP BY 1, 2, 3
            HAVING COUNT(*) > 1
        )
    """).fetchone()[0]

    if duplicate_experience:
        raise ValueError(
            "Duplicate player experience records: "
            f"{duplicate_experience}"
        )

    print(
        "Career history records:",
        f"{row_count(con, 'v4_player_experience_snapshots'):,}"
    )

    # ==========================================
    # 3. JOIN EXPERIENCE TO BOTH RANKINGS
    # ==========================================

    print("2. Joining experience to ranked players...")

    fields = ",\n".join(
        f"s.{q(metric)}"
        for metric in EXPERIENCE_METRICS
    )

    con.execute(f"""
        CREATE OR REPLACE TABLE
            v4_ranked_player_experience_completed AS

        SELECT
            CAST(r.game_id AS VARCHAR) AS game_id,
            r.team_id,
            r.season_start_year,
            CAST(r.game_date AS DATE) AS game_date,
            r.ranking_method,
            r.player_rank,
            CAST(r.player_id AS VARCHAR) AS player_id,
            r.first_name,
            r.last_name,

            r.minutes_rank_value
                AS game_minutes_proxy,

            {fields}

        FROM v4_dual_ranked_players r

        LEFT JOIN v4_player_experience_snapshots s
          ON CAST(r.game_id AS VARCHAR) = s.game_id
         AND r.team_id = s.team_id
         AND CAST(r.player_id AS VARCHAR)
             = s.player_id
    """)

    missing = con.execute("""
        SELECT COUNT(*)
        FROM v4_ranked_player_experience_completed
        WHERE career_games_observed IS NULL
    """).fetchone()[0]

    print(
        "Ranked players without experience history:",
        missing
    )

    if missing:
        raise ValueError(
            "Ranked players have no matching "
            "career history."
        )

    # ==========================================
    # 4. COMPLETED TOP-FIVE EXPERIENCE
    # ==========================================

    print("3. Summarizing top-five experience...")

    aggregate_expressions = []
    completed_metrics = []

    for metric in EXPERIENCE_METRICS:

        m = q(metric)

        formulas = {
            "mean": f"AVG({m})",
            "median": f"MEDIAN({m})",
            "std": f"STDDEV_SAMP({m})",
            "min": f"MIN({m})",
            "max": f"MAX({m})",
            "range": f"MAX({m}) - MIN({m})",
            "sum": f"SUM({m})",
            "weighted_mean": (
                f"SUM({m} * game_minutes_proxy)"
                "/ NULLIF(SUM(game_minutes_proxy), 0)"
            ),
        }

        for stat in SUMMARY_STATS:

            output = f"{metric}_{stat}"

            aggregate_expressions.append(
                f"{formulas[stat]} AS {q(output)}"
            )

            completed_metrics.append(output)

        # Experience of each specific ranked slot.
        for rank in range(1, 6):

            output = f"r{rank}_{metric}"

            aggregate_expressions.append(f"""
                MAX(
                    CASE WHEN player_rank = {rank}
                    THEN {m} END
                ) AS {q(output)}
            """)

            completed_metrics.append(output)

    # Heuristic experience thresholds.
    experience_flags = {
        "share_under_25_career_games":
            "career_games_observed < 25",
        "share_under_100_career_games":
            "career_games_observed < 100",
        "share_500plus_career_games":
            "career_games_observed >= 500",
    }

    for name, condition in experience_flags.items():

        aggregate_expressions.append(f"""
            AVG(
                CASE WHEN {condition}
                THEN 1.0 ELSE 0.0 END
            ) AS {q(name)}
        """)

        completed_metrics.append(name)

    aggregate_sql = ",\n".join(
        aggregate_expressions
    )

    con.execute(f"""
        CREATE OR REPLACE TABLE
            v4_top5_experience_aggregated AS

        SELECT
            game_id,
            team_id,
            ranking_method,
            COUNT(*) AS player_count,

            {aggregate_sql}

        FROM v4_ranked_player_experience_completed

        GROUP BY 1, 2, 3

        HAVING COUNT(*) = 5
    """)

    # Preserve team-games with missing box scores.
    # Never silently skip them in rolling windows.

    metric_fields = ",\n".join(
        f"a.{q(name)} AS {q(name)}"
        for name in completed_metrics
    )

    con.execute(f"""
        CREATE OR REPLACE TABLE
            v4_team_experience_completed AS

        WITH schedule AS (
            SELECT
                CAST(game_id AS VARCHAR) AS game_id,
                team_id,
                season_start_year,
                CAST(game_date AS DATE) AS game_date

            FROM regular_season_team_games_corrected

            WHERE season_start_year >= {START_SEASON}
        ),

        methods AS (
            SELECT *
            FROM (
                VALUES ('minutes'), ('impact')
            ) AS t(ranking_method)
        )

        SELECT
            s.game_id,
            s.team_id,
            s.season_start_year,
            s.game_date,
            m.ranking_method,

            {metric_fields}

        FROM schedule s

        CROSS JOIN methods m

        LEFT JOIN v4_top5_experience_aggregated a
          ON s.game_id = a.game_id
         AND s.team_id = a.team_id
         AND m.ranking_method = a.ranking_method
    """)

    print(
        "Completed team-ranking rows:",
        f"{row_count(con, 'v4_team_experience_completed'):,}"
    )

    print(
        "Experience summaries per ranking:",
        len(completed_metrics)
    )

    # ==========================================
    # 5. BUILD PREGAME LAGS AND ROLLING STATS
    # ==========================================

    print("4. Building historical experience features...")

    order = """
        PARTITION BY
            team_id,
            season_start_year,
            ranking_method
        ORDER BY game_date, game_id
    """

    expressions = []
    model_fields = []

    for metric in completed_metrics:

        expressions.append(f"""
            LAG({q(metric)}, 1)
            OVER ({order})
            AS {q(metric + '_lag1')}
        """)

        model_fields.append(
            metric + "_lag1"
        )

        for window in [3, 7, 15]:

            frame = (
                f"{order} "
                f"ROWS BETWEEN {window} PRECEDING "
                "AND 1 PRECEDING"
            )

            for stat, function in [
                ("mean", "AVG"),
                ("median", "MEDIAN"),
                ("std", "STDDEV_SAMP"),
            ]:

                output = (
                    f"{metric}_roll{window}_{stat}"
                )

                expressions.append(f"""
                    {function}({q(metric)})
                    OVER ({frame})
                    AS {q(output)}
                """)

                if (
                    f"roll{window}_{stat}"
                    in MODEL_SUFFIXES
                ):
                    model_fields.append(output)

    feature_sql = ",\n".join(expressions)

    con.execute(f"""
        CREATE OR REPLACE TABLE
            v4_team_experience_pregame AS

        SELECT
            game_id,
            team_id,
            season_start_year,
            game_date,
            ranking_method,

            {feature_sql}

        FROM v4_team_experience_completed
    """)

    print(
        "Pregame team-ranking rows:",
        f"{row_count(con, 'v4_team_experience_pregame'):,}"
    )

    # ==========================================
    # 6. PIVOT BOTH RANKINGS
    # ==========================================

    print("5. Combining minutes and impact rankings...")

    pivot_expressions = []
    wide_columns = []

    for method in ["minutes", "impact"]:

        for field in model_fields:

            output = f"{method}_{field}"

            pivot_expressions.append(f"""
                MAX(
                    CASE
                        WHEN ranking_method = '{method}'
                        THEN {q(field)}
                    END
                ) AS {q(output)}
            """)

            wide_columns.append(output)

    pivot_sql = ",\n".join(pivot_expressions)

    con.execute(f"""
        CREATE OR REPLACE TABLE
            v4_experience_team_features AS

        SELECT
            game_id,
            team_id,

            {pivot_sql}

        FROM v4_team_experience_pregame

        GROUP BY 1, 2
    """)

    # ==========================================
    # 7. JOIN HOME AND AWAY TO V4
    # ==========================================

    print("6. Joining experience features to V4...")

    additions = []

    for column in wide_columns:

        additions.append(
            f"h.{q(column)} AS "
            f"{q('home_exp_' + column)}"
        )

        additions.append(
            f"a.{q(column)} AS "
            f"{q('away_exp_' + column)}"
        )

    addition_sql = ",\n".join(additions)

    con.execute(f"""
        CREATE OR REPLACE TABLE
            model_features_v4_experience AS

        SELECT
            v4.*,
            {addition_sql}

        FROM model_features_v4_structural v4

        LEFT JOIN v4_experience_team_features h
          ON CAST(v4.game_id AS VARCHAR) = h.game_id
         AND v4.home_team_id = h.team_id

        LEFT JOIN v4_experience_team_features a
          ON CAST(v4.game_id AS VARCHAR) = a.game_id
         AND v4.away_team_id = a.team_id
    """)

    # ==========================================
    # 8. VALIDATION
    # ==========================================

    print("\n=== EXPERIENCE FEATURE VALIDATION ===")

    original_games = row_count(
        con, "model_features_v4_structural"
    )

    result = con.execute("""
        SELECT
            COUNT(*),
            COUNT(DISTINCT game_id)
        FROM model_features_v4_experience
    """).fetchone()

    if (
        result[0] != original_games
        or result[1] != original_games
    ):
        raise ValueError(
            "Game count changed during experience join."
        )

    opener_leakage = con.execute("""
        WITH numbered AS (
            SELECT
                *,
                ROW_NUMBER() OVER (
                    PARTITION BY
                        team_id,
                        season_start_year,
                        ranking_method
                    ORDER BY game_date, game_id
                ) AS rn

            FROM v4_team_experience_pregame
        )

        SELECT COUNT(*)
        FROM numbered
        WHERE rn = 1
          AND (
              career_games_observed_mean_lag1
                  IS NOT NULL
              OR career_games_observed_mean_roll7_mean
                  IS NOT NULL
          )
    """).fetchone()[0]

    if opener_leakage:
        raise ValueError(
            "Season-opening experience leakage."
        )

    print("Season-opening experience leakage: 0")
    print(f"Games: {result[0]:,}")
    print(f"Unique games: {result[1]:,}")

    model_columns = len(
        columns(con, "model_features_v4_experience")
    )

    print(f"Total columns: {model_columns:,}")
    print(
        f"New experience columns: "
        f"{2 * len(wide_columns):,}"
    )

    # ==========================================
    # 9. EXAMPLE: KINGS VS SUNS
    # ==========================================

    print("\n=== KINGS VS SUNS PREGAME EXPERIENCE ===")

    example = con.execute("""
        SELECT
            game_id,

            ROUND(
                home_exp_minutes_career_games_observed_mean_lag1,
                1
            ) AS kings_avg_career_games,

            ROUND(
                away_exp_minutes_career_games_observed_mean_lag1,
                1
            ) AS suns_avg_career_games,

            ROUND(
                home_exp_impact_career_games_observed_median_lag1,
                1
            ) AS kings_impact_median_games,

            ROUND(
                away_exp_impact_career_games_observed_median_lag1,
                1
            ) AS suns_impact_median_games,

            ROUND(
                home_exp_minutes_career_games_observed_std_lag1,
                1
            ) AS kings_experience_std,

            ROUND(
                away_exp_minutes_career_games_observed_std_lag1,
                1
            ) AS suns_experience_std

        FROM model_features_v4_experience

        WHERE game_id = '22401200'
    """).df()

    print(example.to_string(index=False))

    print("\n=== CREATED TABLES ===")

    for name in [
        "v4_player_experience_snapshots",
        "v4_ranked_player_experience_completed",
        "v4_top5_experience_aggregated",
        "v4_team_experience_completed",
        "v4_team_experience_pregame",
        "v4_experience_team_features",
        "model_features_v4_experience",
    ]:
        print(" ", name)

    print("\nPlayer experience features completed!")
    print(
        "Cumulative minutes are provisional proxies."
    )
    print(
        "The 2025 season remains reserved "
        "for final model evaluation."
    )

finally:
    con.close()
