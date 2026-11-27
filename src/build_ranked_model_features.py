
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "nba.duckdb"

FAMILIES = {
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

STAT_SUFFIXES = [
    "lag1",
    "roll3_mean",
    "roll7_mean",
    "roll15_mean",
    "roll30_mean",
    "roll7_std",
    "roll15_std",
]

RANKING_METHODS = ["minutes", "impact"]
RANKS = range(1, 6)


def q(name):
    return '"' + name.replace('"', '""') + '"'


def get_columns(con, table):
    return {
        row[1]
        for row in con.execute(
            f"PRAGMA table_info('{table}')"
        ).fetchall()
    }


def count_rows(con, table):
    return con.execute(
        f"SELECT COUNT(*) FROM {table}"
    ).fetchone()[0]


con = duckdb.connect(str(DB))

try:
    print("\n=== BUILDING MODEL-READY RANK FEATURES ===")

    # ==========================================
    # 1. VALIDATE SOURCE TABLES
    # ==========================================

    print("1. Checking existing feature families...")

    selected = []
    joins = []

    for family, metrics in FAMILIES.items():

        table = f"v4_pregame_rank_{family}"
        alias = family[0]

        # Unique aliases: workload=w,
        # production=p, defense=d, shooting=s.
        aliases = {
            "workload": "w",
            "production": "p",
            "defense_rebounding": "d",
            "shooting": "s",
        }

        alias = aliases[family]

        available = get_columns(con, table)

        joins.append(f"""
            LEFT JOIN {table} {alias}
              ON b.game_id = {alias}.game_id
             AND b.team_id = {alias}.team_id
             AND b.ranking_method =
                 {alias}.ranking_method
             AND b.player_rank =
                 {alias}.player_rank
        """)

        for metric in metrics:

            for suffix in STAT_SUFFIXES:

                source_col = f"{metric}_{suffix}"

                if source_col not in available:
                    raise ValueError(
                        f"Missing {table}.{source_col}"
                    )

                selected.append(
                    (alias, source_col)
                )

    print(
        f"Selected statistics per ranked player: "
        f"{len(selected)}"
    )

    print(
        "Ranked player positions per team: 10"
    )

    # ==========================================
    # 2. CREATE LONG COMBINED FEATURE TABLE
    # ==========================================

    print("2. Combining pregame feature families...")

    feature_fields = ",\n".join(
        f"{alias}.{q(col)} AS {q(col)}"
        for alias, col in selected
    )

    join_sql = "\n".join(joins)

    con.execute(f"""
        CREATE OR REPLACE TABLE
            v4_ranked_selected_long AS

        SELECT
            b.game_id,
            b.team_id,
            b.season_start_year,
            b.game_date,
            b.ranking_method,
            b.player_rank,
            {feature_fields}

        FROM v4_ranked_pregame_base b

        {join_sql}
    """)

    expected_long = count_rows(
        con, "v4_ranked_pregame_base"
    )

    actual_long = count_rows(
        con, "v4_ranked_selected_long"
    )

    if actual_long != expected_long:
        raise ValueError(
            "Row count changed in feature-family joins."
        )

    print(f"Long feature rows: {actual_long:,}")

    # ==========================================
    # 3. PIVOT INTO ONE ROW PER TEAM-GAME
    # ==========================================

    print("3. Pivoting ranking positions...")

    expressions = []
    wide_columns = []

    for method in RANKING_METHODS:

        for rank in RANKS:

            for _, source_col in selected:

                output_col = (
                    f"{method}_r{rank}_{source_col}"
                )

                expression = f"""
                    MAX(
                        CASE
                            WHEN ranking_method =
                                 '{method}'
                             AND player_rank = {rank}
                            THEN {q(source_col)}
                        END
                    ) AS {q(output_col)}
                """

                expressions.append(expression)
                wide_columns.append(output_col)

    pivot_fields = ",\n".join(expressions)

    con.execute(f"""
        CREATE OR REPLACE TABLE
            v4_ranked_team_features AS

        SELECT
            game_id,
            team_id,
            {pivot_fields}

        FROM v4_ranked_selected_long

        GROUP BY game_id, team_id
    """)

    expected_team_games = con.execute("""
        SELECT COUNT(*)
        FROM regular_season_team_games_corrected
        WHERE season_start_year >= 2015
    """).fetchone()[0]

    actual_team_games = count_rows(
        con, "v4_ranked_team_features"
    )

    if actual_team_games != expected_team_games:
        raise ValueError(
            "Incomplete team-game feature coverage."
        )

    print(
        f"Team-games: {actual_team_games:,}"
    )

    print(
        f"Rank-specific columns: "
        f"{len(wide_columns):,}"
    )

    # ==========================================
    # 4. JOIN WITH V4 GAME-CONTROL FEATURES
    # ==========================================

    print("4. Joining ranked features to V4...")

    additions = []

    for column in wide_columns:
        additions.append(
            f"h.{q(column)} AS "
            f"{q('home_' + column)}"
        )

        additions.append(
            f"a.{q(column)} AS "
            f"{q('away_' + column)}"
        )

    overlap_cols = [
        col
        for col in get_columns(
            con, "v4_pregame_rank_overlap"
        )
        if col.startswith("overlap_")
    ]

    for column in sorted(overlap_cols):

        additions.append(
            f"oh.{q(column)} AS "
            f"{q('home_rank_' + column)}"
        )

        additions.append(
            f"oa.{q(column)} AS "
            f"{q('away_rank_' + column)}"
        )

    additions_sql = ",\n".join(additions)

    con.execute(f"""
        CREATE OR REPLACE TABLE
            model_features_v4_ranked AS

        SELECT
            v4.*,
            {additions_sql}

        FROM model_features_v4_flow v4

        LEFT JOIN v4_ranked_team_features h
          ON CAST(v4.game_id AS VARCHAR) = h.game_id
         AND v4.home_team_id = h.team_id

        LEFT JOIN v4_ranked_team_features a
          ON CAST(v4.game_id AS VARCHAR) = a.game_id
         AND v4.away_team_id = a.team_id

        LEFT JOIN v4_pregame_rank_overlap oh
          ON CAST(v4.game_id AS VARCHAR) = oh.game_id
         AND v4.home_team_id = oh.team_id

        LEFT JOIN v4_pregame_rank_overlap oa
          ON CAST(v4.game_id AS VARCHAR) = oa.game_id
         AND v4.away_team_id = oa.team_id
    """)

    # ==========================================
    # 5. VALIDATION
    # ==========================================

    print("\n=== VALIDATION ===")

    games = con.execute("""
        SELECT
            COUNT(*) AS rows,
            COUNT(DISTINCT game_id) AS games
        FROM model_features_v4_ranked
    """).fetchone()

    original_games = count_rows(
        con, "model_features_v4_flow"
    )

    if (
        games[0] != original_games
        or games[1] != original_games
    ):
        raise ValueError(
            "Game counts changed during model join."
        )

    total_columns = len(
        get_columns(
            con, "model_features_v4_ranked"
        )
    )

    original_columns = len(
        get_columns(
            con, "model_features_v4_flow"
        )
    )

    print(f"Games: {games[0]:,}")
    print(f"Unique games: {games[1]:,}")
    print(f"Total columns: {total_columns:,}")
    print(
        f"New ranked columns: "
        f"{total_columns - original_columns:,}"
    )

    # Verify season-opening games do not
    # contain current-season rank history.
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
                ) AS rn

            FROM v4_ranked_pregame_base
        )

        SELECT COUNT(*)

        FROM numbered n

        JOIN v4_ranked_selected_long l
          ON n.game_id = l.game_id
         AND n.team_id = l.team_id
         AND n.ranking_method = l.ranking_method
         AND n.player_rank = l.player_rank

        WHERE n.rn = 1
          AND (
              l.points_lag1 IS NOT NULL
              OR l.game_score_lag1 IS NOT NULL
              OR l.minutes_rank_value_lag1 IS NOT NULL
          )
    """).fetchone()[0]

    if opener_leakage:
        raise ValueError(
            "Season-opening rank leakage detected."
        )

    print("Season-opening rank leakage: 0")

    coverage = con.execute("""
        SELECT
            season_start_year,
            COUNT(*) AS games,

            ROUND(
                100.0 *
                COUNT(home_minutes_r1_points_lag1)
                / COUNT(*), 1
            ) AS home_minutes_pct,

            ROUND(
                100.0 *
                COUNT(away_impact_r1_game_score_lag1)
                / COUNT(*), 1
            ) AS away_impact_pct

        FROM model_features_v4_ranked

        WHERE season_start_year BETWEEN 2019 AND 2025

        GROUP BY 1
        ORDER BY 1
    """).df()

    print("\n=== RECENT-SEASON FEATURE COVERAGE ===")
    print(
        coverage.to_string(index=False)
    )

    # ==========================================
    # 6. EXAMPLE PRE-GAME VALUES
    # ==========================================

    example = con.execute("""
        SELECT
            game_id,
            season_start_year,

            home_minutes_r1_points_lag1,
            home_minutes_r1_points_roll7_mean,

            home_impact_r1_game_score_lag1,
            home_impact_r1_game_score_roll7_mean,

            away_minutes_r1_points_lag1,
            away_impact_r1_game_score_lag1,

            home_rank_overlap_lag1,
            away_rank_overlap_lag1

        FROM model_features_v4_ranked

        WHERE game_id = '22401200'
    """).df()

    print("\n=== KINGS VS SUNS PRE-GAME EXAMPLE ===")

    print(
        example.to_string(
            index=False,
            max_colwidth=35,
        )
    )

    print("\n=== CREATED TABLES ===")
    print("v4_ranked_selected_long")
    print("v4_ranked_team_features")
    print("model_features_v4_ranked")

    print(
        "\nAll selected ranked statistics are "
        "from earlier completed games."
    )

    print(
        "Other rolling statistics remain "
        "available in the original family tables."
    )

    print(
        "2025-26 remains reserved for "
        "final evaluation."
    )

    print("\nRanked model features completed!")

finally:
    con.close()
