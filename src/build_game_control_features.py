
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "nba.duckdb"

START_SEASON = 2015
WINDOWS = [3, 7, 15, 30]

# Output name -> (source table, source column)
METRICS = {
    "biggest_lead": ("team_statistics", "biggestLead"),
    "lead_changes": ("team_statistics", "leadChanges"),
    "times_tied": ("team_statistics", "timesTied"),
    "bench_points": ("team_statistics", "benchPoints"),
    "possessions": ("team_statistics_extended", "possessions"),
    "pace": ("team_statistics_extended", "pace"),
    "estimated_pace": ("team_statistics_extended", "estimatedPace"),
    "offensive_rating": ("team_statistics_extended", "offensiveRating"),
    "defensive_rating": ("team_statistics_extended", "defensiveRating"),
    "estimated_offensive_rating": (
        "team_statistics_extended",
        "estimatedOffensiveRating",
    ),
    "estimated_defensive_rating": (
        "team_statistics_extended",
        "estimatedDefensiveRating",
    ),
}

# Team-relative quantities suitable for home-away differences.
# Lead changes, ties, and pace can be shared by both teams.
DIFFERENCE_METRICS = {
    "biggest_lead",
    "bench_points",
    "offensive_rating",
    "defensive_rating",
    "estimated_offensive_rating",
    "estimated_defensive_rating",
    "players_used",
}

def quote(value):
    return '"' + value.replace('"', '""') + '"'


def aggregate_source(source, alias):
    selected = []

    for feature, (table, column) in METRICS.items():
        if table == source:
            selected.append(
                f"MAX(TRY_CAST({quote(column)} AS DOUBLE)) "
                f"AS {quote(feature)}"
            )

    fields = ",\n            ".join(selected)

    return f"""
        SELECT
            CAST(gameId AS VARCHAR) AS game_id,
            TRY_CAST(teamId AS BIGINT) AS team_id,
            {fields}
        FROM {source}
        GROUP BY 1, 2
    """


con = duckdb.connect(str(DB))

try:
    print("\n=== BUILDING GAME-CONTROL FEATURES ===")

    # ==========================================
    # 1. CHECK DATE CONSISTENCY
    # ==========================================

    same_day = con.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT
                team_id,
                season_start_year,
                CAST(game_date AS DATE) AS game_date,
                COUNT(*) AS n
            FROM regular_season_team_games_corrected
            WHERE season_start_year >= ?
            GROUP BY 1, 2, 3
            HAVING COUNT(*) > 1
        )
    """, [START_SEASON]).fetchone()[0]

    if same_day:
        raise ValueError(
            f"Found {same_day} team/date duplicates. "
            "Need strict date-based history handling."
        )

    print("Same-day team-game conflicts: 0")

    # ==========================================
    # 2. COMBINE RAW COMPLETED-GAME METRICS
    # ==========================================

    print("1. Combining team statistics...")

    standard = aggregate_source(
        "team_statistics", "s"
    )
    extended = aggregate_source(
        "team_statistics_extended", "e"
    )

    standard_features = [
        name for name, (table, _) in METRICS.items()
        if table == "team_statistics"
    ]

    extended_features = [
        name for name, (table, _) in METRICS.items()
        if table == "team_statistics_extended"
    ]

    projections = [
        f"s.{quote(name)} AS {quote('flow_' + name)}"
        for name in standard_features
    ] + [
        f"e.{quote(name)} AS {quote('flow_' + name)}"
        for name in extended_features
    ]

    projections.append(
        "p.players_used AS flow_players_used"
    )

    fields = ",\n            ".join(projections)

    con.execute(f"""
        CREATE OR REPLACE TABLE team_game_control_raw AS

        WITH standard AS (
            {standard}
        ),

        extended AS (
            {extended}
        ),

        participation AS (
            SELECT
                CAST(game_id AS VARCHAR) AS game_id,
                team_id,
                COUNT(*) FILTER (
                    WHERE minutes_rank_value > 0
                ) AS players_used
            FROM player_games_clean
            GROUP BY 1, 2
        )

        SELECT
            CAST(t.game_id AS VARCHAR) AS game_id,
            t.team_id,
            t.season_start_year,
            CAST(t.game_date AS DATE) AS game_date,
            {fields}

        FROM regular_season_team_games_corrected t

        LEFT JOIN standard s
          ON CAST(t.game_id AS VARCHAR) = s.game_id
         AND t.team_id = s.team_id

        LEFT JOIN extended e
          ON CAST(t.game_id AS VARCHAR) = e.game_id
         AND t.team_id = e.team_id

        LEFT JOIN participation p
          ON CAST(t.game_id AS VARCHAR) = p.game_id
         AND t.team_id = p.team_id

        WHERE t.season_start_year >= {START_SEASON}
    """)

    # ==========================================
    # 3. LAG AND ROLL EVERY METRIC
    # ==========================================

    print("2. Creating lagged and rolling statistics...")

    raw_metrics = [
        "flow_" + name for name in METRICS
    ] + ["flow_players_used"]

    order = """
        PARTITION BY team_id, season_start_year
        ORDER BY game_date, game_id
    """

    expressions = []
    generated = []

    for metric in raw_metrics:

        lag_name = f"{metric}_lag1"

        expressions.append(
            f"LAG({quote(metric)}) OVER "
            f"({order}) AS {quote(lag_name)}"
        )

        generated.append((metric, lag_name))

        for window in WINDOWS:

            frame = (
                f"{order} "
                f"ROWS BETWEEN {window} PRECEDING "
                "AND 1 PRECEDING"
            )

            statistics = {
                "mean": "AVG",
                "median": "MEDIAN",
                "std": "STDDEV_SAMP",
                "min": "MIN",
                "max": "MAX",
                "count": "COUNT",
            }

            for suffix, function in statistics.items():

                name = (
                    f"{metric}_roll{window}_{suffix}"
                )

                expressions.append(
                    f"{function}({quote(metric)}) "
                    f"OVER ({frame}) AS {quote(name)}"
                )

                generated.append((metric, name))

    feature_sql = ",\n            ".join(expressions)

    con.execute(f"""
        CREATE OR REPLACE TABLE team_game_control_pregame AS

        SELECT
            game_id,
            team_id,
            season_start_year,
            game_date,
            {feature_sql}

        FROM team_game_control_raw
    """)

    # ==========================================
    # 4. JOIN HOME AND AWAY FEATURES TO V3
    # ==========================================

    print("3. Joining historical features to V3...")

    all_columns = [name for _, name in generated]

    additions = []

    for column in all_columns:

        additions.append(
            f"h.{quote(column)} "
            f"AS {quote('home_' + column)}"
        )

        additions.append(
            f"a.{quote(column)} "
            f"AS {quote('away_' + column)}"
        )

        source_metric = next(
            metric
            for metric, name in generated
            if name == column
        )

        short_metric = source_metric.removeprefix("flow_")

        if short_metric in DIFFERENCE_METRICS:
            additions.append(
                f"(h.{quote(column)} - a.{quote(column)}) "
                f"AS {quote('diff_' + column)}"
            )

    add_sql = ",\n            ".join(additions)

    con.execute(f"""
        CREATE OR REPLACE TABLE model_features_v4_flow AS

        SELECT
            v3.*,
            {add_sql}

        FROM model_features_v3 v3

        LEFT JOIN team_game_control_pregame h
          ON CAST(v3.game_id AS VARCHAR) = h.game_id
         AND v3.home_team_id = h.team_id

        LEFT JOIN team_game_control_pregame a
          ON CAST(v3.game_id AS VARCHAR) = a.game_id
         AND v3.away_team_id = a.team_id
    """)

    # ==========================================
    # 5. VALIDATION
    # ==========================================

    print("\n=== V4 GAME-CONTROL RESULTS ===")

    result = con.execute("""
        SELECT
            COUNT(*) AS rows,
            COUNT(DISTINCT game_id) AS unique_games
        FROM model_features_v4_flow
    """).fetchone()

    base_rows = con.execute("""
        SELECT COUNT(*)
        FROM model_features_v3
    """).fetchone()[0]

    if result[0] != base_rows or result[1] != base_rows:
        raise ValueError(
            "Game count changed during V4 join."
        )

    total_columns = len(
        con.execute("""
            DESCRIBE model_features_v4_flow
        """).fetchall()
    )

    base_columns = len(
        con.execute("""
            DESCRIBE model_features_v3
        """).fetchall()
    )

    print(f"Games: {result[0]:,}")
    print(f"Unique games: {result[1]:,}")
    print(f"Columns: {total_columns:,}")
    print(f"New columns: {total_columns - base_columns:,}")

    coverage = con.execute("""
        SELECT
            season_start_year,
            COUNT(*) AS games,
            ROUND(
                100.0 * COUNT(home_flow_pace_lag1)
                / COUNT(*), 1
            ) AS pace_pct,
            ROUND(
                100.0 * COUNT(home_flow_biggest_lead_lag1)
                / COUNT(*), 1
            ) AS lead_pct,
            ROUND(
                100.0 * COUNT(home_flow_players_used_lag1)
                / COUNT(*), 1
            ) AS rotation_pct
        FROM model_features_v4_flow
        WHERE season_start_year BETWEEN 2019 AND 2025
        GROUP BY season_start_year
        ORDER BY season_start_year
    """).df()

    print("\n=== PREGAME FEATURE COVERAGE ===")
    print(
        coverage.to_string(index=False)
    )

    # First game of each season must have no
    # within-season lagged history.
    opener_leakage = con.execute("""
        WITH ranked AS (
            SELECT
                *,
                ROW_NUMBER() OVER (
                    PARTITION BY team_id, season_start_year
                    ORDER BY game_date, game_id
                ) AS rn
            FROM team_game_control_pregame
        )
        SELECT COUNT(*)
        FROM ranked
        WHERE rn = 1
          AND (
              flow_pace_lag1 IS NOT NULL
              OR flow_players_used_lag1 IS NOT NULL
              OR flow_biggest_lead_lag1 IS NOT NULL
          )
    """).fetchone()[0]

    if opener_leakage:
        raise ValueError(
            "Season opener contains lagged data."
        )

    print("\nSeason-opening history leakage: 0")

    print("\nCreated:")
    print("  team_game_control_raw")
    print("  team_game_control_pregame")
    print("  model_features_v4_flow")

    print("\nGame-control features built successfully.")
    print(
        "2025-26 remains reserved for final evaluation."
    )

finally:
    con.close()
