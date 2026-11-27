
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "nba.duckdb"

START_SEASON = 2015

# Original source-column names from player_statistics.
STATS = {
    "points": "points",
    "assists": "assists",
    "rebounds": "reboundsTotal",
    "offensive_rebounds": "reboundsOffensive",
    "defensive_rebounds": "reboundsDefensive",
    "steals": "steals",
    "blocks": "blocks",
    "turnovers": "turnovers",
    "field_goals_made": "fieldGoalsMade",
    "field_goals_attempted": "fieldGoalsAttempted",
    "field_goal_pct": "fieldGoalsPercentage",
    "threes_made": "threePointersMade",
    "threes_attempted": "threePointersAttempted",
    "three_point_pct": "threePointersPercentage",
    "free_throws_made": "freeThrowsMade",
    "free_throws_attempted": "freeThrowsAttempted",
    "free_throw_pct": "freeThrowsPercentage",
    "personal_fouls": "foulsPersonal",
    "plus_minus": "plusMinusPoints",
}

con = duckdb.connect(str(DB))

try:
    print("\n=== BUILDING DUAL-RANKED PLAYER DATA ===")

    # ==========================================
    # 1. VALIDATE REQUIRED SOURCE COLUMNS
    # ==========================================

    raw_columns = {
        row[1]
        for row in con.execute(
            "PRAGMA table_info('player_statistics')"
        ).fetchall()
    }

    clean_columns = {
        row[1]
        for row in con.execute(
            "PRAGMA table_info('player_games_clean')"
        ).fetchall()
    }

    missing_stats = [
        original
        for original in STATS.values()
        if original not in raw_columns
    ]

    if missing_stats:
        raise ValueError(
            "Missing raw player statistics: "
            + ", ".join(missing_stats)
        )

    player_id_col = next(
        (
            col
            for col in [
                "person_id",
                "personId",
                "player_id",
            ]
            if col in clean_columns
        ),
        None,
    )

    if player_id_col is None:
        raise ValueError(
            "Cannot identify clean player ID column."
        )

    required_clean = {
        "game_id",
        "team_id",
        "minutes_rank_value",
        "first_name",
        "last_name",
    }

    missing_clean = required_clean - clean_columns

    if missing_clean:
        raise ValueError(
            f"Missing clean columns: {missing_clean}"
        )

    # ==========================================
    # 2. CREATE COMPLETE PLAYER-GAME RECORDS
    # ==========================================

    print("1. Preparing complete player box scores...")

    stat_expressions = ",\n            ".join(
        f"""
        TRY_CAST(r."{original}" AS DOUBLE)
            AS {name}
        """
        for name, original in STATS.items()
    )

    con.execute(f"""
        CREATE OR REPLACE TABLE v4_player_game_stats AS

        WITH original AS (
            SELECT *
            FROM player_statistics
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY gameId, personId
                ORDER BY
                    TRY_CAST(
                        numMinutes AS DOUBLE
                    ) DESC NULLS LAST,
                    TRY_CAST(
                        points AS DOUBLE
                    ) DESC NULLS LAST
            ) = 1
        ),

        matched AS (
            SELECT
                CAST(p.game_id AS VARCHAR)
                    AS game_id,

                p.team_id,

                t.season_start_year,

                CAST(t.game_date AS DATE)
                    AS game_date,

                CAST(
                    p."{player_id_col}" AS VARCHAR
                ) AS player_id,

                p.first_name,
                p.last_name,

                p.minutes_rank_value,

                CASE
                    WHEN r.gameId IS NOT NULL
                    THEN TRUE
                    ELSE FALSE
                END AS matched_original_boxscore,

                {stat_expressions}

            FROM player_games_clean p

            JOIN regular_season_team_games_corrected t
              ON p.game_id = t.game_id
             AND p.team_id = t.team_id

            LEFT JOIN original r
              ON CAST(p.game_id AS VARCHAR)
                    = CAST(r.gameId AS VARCHAR)
             AND CAST(p."{player_id_col}" AS VARCHAR)
                    = CAST(r.personId AS VARCHAR)

            WHERE t.season_start_year >= {START_SEASON}
              AND p.minutes_rank_value > 0
              AND p."{player_id_col}" IS NOT NULL
              AND NOT COALESCE(
                  t.requires_boxscore_review,
                  FALSE
              )
        )

        SELECT
            *,

            (
                points
                + 0.4 * field_goals_made
                - 0.7 * field_goals_attempted
                - 0.4 * (
                    free_throws_attempted
                    - free_throws_made
                )
                + 0.7 * offensive_rebounds
                + 0.3 * defensive_rebounds
                + steals
                + 0.7 * assists
                + 0.7 * blocks
                - 0.4 * personal_fouls
                - turnovers
            ) AS game_score

        FROM matched
    """)

    # ==========================================
    # 3. VERIFY PLAYER-GAME UNIQUENESS
    # ==========================================

    duplicates = con.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT
                game_id,
                team_id,
                player_id
            FROM v4_player_game_stats
            GROUP BY 1, 2, 3
            HAVING COUNT(*) > 1
        )
    """).fetchone()[0]

    if duplicates:
        raise ValueError(
            f"Duplicate player-game records: {duplicates}"
        )

    print("Duplicate player-game records: 0")

    # ==========================================
    # 4. CREATE BOTH PLAYER RANKINGS
    # ==========================================

    print("2. Ranking players by minutes and impact...")

    con.execute("""
        CREATE OR REPLACE TABLE v4_dual_ranked_players AS

        WITH ranked AS (
            SELECT
                *,

                ROW_NUMBER() OVER (
                    PARTITION BY game_id, team_id
                    ORDER BY
                        minutes_rank_value DESC,
                        player_id
                ) AS minutes_rank,

                ROW_NUMBER() OVER (
                    PARTITION BY game_id, team_id
                    ORDER BY
                        game_score DESC NULLS LAST,
                        minutes_rank_value DESC,
                        player_id
                ) AS impact_rank

            FROM v4_player_game_stats
        )

        SELECT
            'minutes' AS ranking_method,
            minutes_rank AS player_rank,
            * EXCLUDE (minutes_rank, impact_rank)

        FROM ranked
        WHERE minutes_rank <= 5

        UNION ALL

        SELECT
            'impact' AS ranking_method,
            impact_rank AS player_rank,
            * EXCLUDE (minutes_rank, impact_rank)

        FROM ranked
        WHERE impact_rank <= 5
          AND game_score IS NOT NULL
    """)

    # ==========================================
    # 5. RANKING VALIDATION
    # ==========================================

    print("3. Validating ranked records...")

    duplicates = con.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT
                game_id,
                team_id,
                ranking_method,
                player_rank
            FROM v4_dual_ranked_players
            GROUP BY 1, 2, 3, 4
            HAVING COUNT(*) > 1
        )
    """).fetchone()[0]

    if duplicates:
        raise ValueError(
            f"Duplicate ranking positions: {duplicates}"
        )

    count_report = con.execute("""
        SELECT
            ranking_method,
            COUNT(*) AS player_rows,
            COUNT(*) FILTER (
                WHERE player_rank = 5
            ) AS complete_top5_team_games,
            COUNT(DISTINCT
                game_id || ':' || team_id
            ) AS team_games

        FROM v4_dual_ranked_players

        GROUP BY 1
        ORDER BY 1
    """).df()

    print("\n=== RANKING COVERAGE ===")
    print(count_report.to_string(index=False))

    boxscore_report = con.execute("""
        SELECT
            season_start_year,
            COUNT(*) AS player_records,
            ROUND(
                100.0 * AVG(
                    CASE
                        WHEN matched_original_boxscore
                        THEN 1.0
                        ELSE 0.0
                    END
                ), 2
            ) AS matched_boxscore_pct,

            ROUND(
                100.0 * COUNT(game_score)
                / COUNT(*), 2
            ) AS valid_game_score_pct

        FROM v4_player_game_stats

        GROUP BY 1
        ORDER BY 1
    """).df()

    print("\n=== SOURCE COVERAGE BY SEASON ===")
    print(boxscore_report.to_string(index=False))

    # ==========================================
    # 6. INSPECT OUR PREVIOUS EXAMPLE
    # ==========================================

    print("\n=== EXAMPLE: KINGS VS SUNS ===")
    print("Completed-game rankings for 22401200")

    example = con.execute("""
        SELECT
            ranking_method,
            player_rank,
            team_id,
            first_name,
            last_name,
            ROUND(
                minutes_rank_value, 2
            ) AS minutes_proxy,
            ROUND(game_score, 2)
                AS game_score,
            points,
            assists,
            rebounds,
            steals,
            blocks,
            turnovers

        FROM v4_dual_ranked_players

        WHERE game_id = '22401200'

        ORDER BY
            team_id,
            ranking_method,
            player_rank
    """).df()

    print(
        example.to_string(
            index=False,
            max_colwidth=18,
        )
    )

    # ==========================================
    # 7. FINAL REPORT
    # ==========================================

    total = con.execute("""
        SELECT COUNT(*)
        FROM v4_dual_ranked_players
    """).fetchone()[0]

    print("\n=== DUAL-RANKING BUILD COMPLETE ===")
    print(f"Ranked player rows: {total:,}")

    print("\nCreated:")
    print("  v4_player_game_stats")
    print("  v4_dual_ranked_players")

    print(
        "\nThese are completed-game statistics. "
        "They are NOT yet pregame features."
    )

    print(
        "We must lag them before joining "
        "them to a prediction dataset."
    )

    print(
        "\nThe minute field remains a ranking proxy "
        "until its encoding is resolved."
    )

    print(
        "The 2025 season has not been used "
        "for model training or tuning."
    )

finally:
    con.close()
