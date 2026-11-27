
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "nba.duckdb"

con = duckdb.connect(str(DB_PATH))

try:
    print("\nBuilding historical top-five player tables...")

    # ==========================================
    # 1. RECOVER PLAYER-TEAM ASSIGNMENTS
    # ==========================================

    print("\n1. Cleaning player records...")

    con.execute("""
        CREATE OR REPLACE TABLE player_games_clean AS
        SELECT
            p.gameId AS game_id,
            g.game_date,
            g.season_start_year,
            g.team_id,
            g.team_name,
            g.is_home,

            p.personId AS player_id,
            p.firstName AS first_name,
            p.lastName AS last_name,

            p.playerteamId AS original_team_id,

            (
                p.playerteamId IS NULL
                OR TRIM(p.playerteamId) = ''
            ) AS team_id_recovered,

            p.numMinutes AS raw_minutes,

            -- Used only for ranking, not exact
            -- minute-based workload calculations.
            TRY_CAST(p.numMinutes AS DOUBLE)
                AS minutes_rank_value,

            TRY_CAST(p.points AS DOUBLE) AS points,
            TRY_CAST(p.assists AS DOUBLE) AS assists,
            TRY_CAST(p.reboundsTotal AS DOUBLE)
                AS rebounds,
            TRY_CAST(p.reboundsOffensive AS DOUBLE)
                AS offensive_rebounds,
            TRY_CAST(p.reboundsDefensive AS DOUBLE)
                AS defensive_rebounds,
            TRY_CAST(p.steals AS DOUBLE) AS steals,
            TRY_CAST(p.blocks AS DOUBLE) AS blocks,
            TRY_CAST(p.turnovers AS DOUBLE)
                AS turnovers,
            TRY_CAST(p.fieldGoalsMade AS DOUBLE)
                AS field_goals_made,
            TRY_CAST(p.fieldGoalsAttempted AS DOUBLE)
                AS field_goals_attempted,
            TRY_CAST(p.threePointersMade AS DOUBLE)
                AS threes_made,
            TRY_CAST(p.threePointersAttempted AS DOUBLE)
                AS threes_attempted,
            TRY_CAST(p.freeThrowsMade AS DOUBLE)
                AS free_throws_made,
            TRY_CAST(p.freeThrowsAttempted AS DOUBLE)
                AS free_throws_attempted,

            p.startingPosition AS starting_position,
            p.comment AS player_comment,

            g.requires_boxscore_review

        FROM player_statistics p
        INNER JOIN regular_season_team_games_corrected g
            ON p.gameId = g.game_id
           AND (
                (
                    TRY_CAST(
                        p.playerteamId AS BIGINT
                    ) = g.team_id
                )
                OR
                (
                    (
                        p.playerteamId IS NULL
                        OR TRIM(p.playerteamId) = ''
                    )
                    AND LOWER(TRIM(p.playerteamName))
                        = LOWER(TRIM(g.team_name))
                )
           )
    """)

    # ==========================================
    # 2. VALIDATE CLEANED PLAYER DATA
    # ==========================================

    print("\n2. Validating player data...")

    summary = con.execute("""
        SELECT
            COUNT(*) AS records,
            COUNT(*) FILTER (
                WHERE team_id_recovered
            ) AS recovered_ids,
            COUNT(*) FILTER (
                WHERE minutes_rank_value > 0
            ) AS positive_minutes
        FROM player_games_clean
    """).fetchone()

    print(f"Matched player records: {summary[0]:,}")
    print(f"Recovered team IDs: {summary[1]:,}")
    print(f"Positive-minute records: {summary[2]:,}")

    duplicates = con.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT
                game_id,
                team_id,
                player_id
            FROM player_games_clean
            GROUP BY 1, 2, 3
            HAVING COUNT(*) > 1
        )
    """).fetchone()[0]

    print(f"Duplicate player-game records: {duplicates:,}")

    if duplicates:
        raise ValueError(
            "Player-game duplicates detected."
        )

    # ==========================================
    # 3. RANK TOP FIVE FROM COMPLETED GAMES
    # ==========================================

    print("\n3. Ranking top-five players...")

    con.execute("""
        CREATE OR REPLACE TABLE player_game_top5 AS

        WITH ranked AS (
            SELECT
                *,

                ROW_NUMBER() OVER (
                    PARTITION BY game_id, team_id
                    ORDER BY
                        minutes_rank_value DESC,
                        player_id
                ) AS minutes_rank

            FROM player_games_clean

            WHERE player_id IS NOT NULL
              AND minutes_rank_value > 0

              -- Final scores were corrected for
              -- these games, but their other player
              -- box-score statistics remain unverified.
              AND NOT requires_boxscore_review
        )

        SELECT *
        FROM ranked
        WHERE minutes_rank <= 5
    """)

    # ==========================================
    # 4. AGGREGATE TOP-FIVE PERFORMANCE
    # ==========================================

    print("\n4. Aggregating team top-five performance...")

    con.execute("""
        CREATE OR REPLACE TABLE top5_team_games AS

        WITH aggregated AS (
            SELECT
                game_id,
                team_id,

                COUNT(*) AS top5_count,

                COUNT(points) AS valid_points_count,
                COUNT(assists) AS valid_assists_count,
                COUNT(rebounds) AS valid_rebounds_count,
                COUNT(turnovers) AS valid_turnovers_count,

                SUM(points) AS top5_points,
                SUM(assists) AS top5_assists,
                SUM(rebounds) AS top5_rebounds,
                SUM(steals) AS top5_steals,
                SUM(blocks) AS top5_blocks,
                SUM(turnovers) AS top5_turnovers,

                SUM(field_goals_made)
                    AS top5_field_goals_made,
                SUM(field_goals_attempted)
                    AS top5_field_goals_attempted,

                SUM(threes_made) AS top5_threes_made,
                SUM(threes_attempted)
                    AS top5_threes_attempted,

                MAX(points) AS top_scorer_points,

                -- A numeric ranking proxy only;
                -- do not interpret as exact minutes.
                SUM(minutes_rank_value)
                    AS top5_minutes_rank_sum

            FROM player_game_top5
            GROUP BY game_id, team_id
        )

        SELECT
            g.game_id,
            g.game_date,
            g.season_start_year,
            g.team_id,
            g.team_name,
            g.is_home,

            COALESCE(a.top5_count, 0) AS top5_count,

            (
                COALESCE(a.top5_count, 0) = 5
                AND COALESCE(a.valid_points_count, 0) = 5
                AND COALESCE(a.valid_assists_count, 0) = 5
                AND COALESCE(a.valid_rebounds_count, 0) = 5
                AND COALESCE(a.valid_turnovers_count, 0) = 5
                AND NOT g.requires_boxscore_review
            ) AS top5_core_complete,

            CASE
                WHEN a.top5_count = 5
                 AND a.valid_points_count = 5
                THEN a.top5_points
                ELSE NULL
            END AS top5_points,

            CASE
                WHEN a.top5_count = 5
                 AND a.valid_assists_count = 5
                THEN a.top5_assists
                ELSE NULL
            END AS top5_assists,

            CASE
                WHEN a.top5_count = 5
                 AND a.valid_rebounds_count = 5
                THEN a.top5_rebounds
                ELSE NULL
            END AS top5_rebounds,

            CASE
                WHEN a.top5_count = 5
                 AND a.valid_turnovers_count = 5
                THEN a.top5_turnovers
                ELSE NULL
            END AS top5_turnovers,

            CASE
                WHEN a.top5_count = 5
                THEN a.top_scorer_points
                ELSE NULL
            END AS top_scorer_points,

            CASE
                WHEN a.top5_count = 5
                 AND g.points > 0
                 AND a.valid_points_count = 5
                THEN a.top5_points / g.points
                ELSE NULL
            END AS top5_scoring_share,

            g.requires_boxscore_review

        FROM regular_season_team_games_corrected g

        LEFT JOIN aggregated a
            ON g.game_id = a.game_id
           AND g.team_id = a.team_id
    """)

    # ==========================================
    # 5. FINAL VALIDATION
    # ==========================================

    print("\n=== TOP-FIVE DATASET SUMMARY ===")

    result = con.execute("""
        SELECT
            COUNT(*) AS team_games,
            COUNT(*) FILTER (
                WHERE top5_count = 5
            ) AS five_player_rotations,
            COUNT(*) FILTER (
                WHERE top5_core_complete
            ) AS complete_core_performances,
            COUNT(*) FILTER (
                WHERE top5_count < 5
            ) AS incomplete_rotations
        FROM top5_team_games
    """).fetchone()

    print(f"Total team-games: {result[0]:,}")
    print(f"Five-player rotations: {result[1]:,}")
    print(f"Complete core performances: {result[2]:,}")
    print(f"Incomplete rotations: {result[3]:,}")

    if result[0] != 133666:
        raise ValueError(
            "Top-five table lost or duplicated team-games."
        )

    print("\n=== COVERAGE FOR RECENT SEASONS ===")

    rows = con.execute("""
        SELECT
            season_start_year,
            COUNT(*) AS team_games,
            COUNT(*) FILTER (
                WHERE top5_core_complete
            ) AS complete_team_games
        FROM top5_team_games
        WHERE season_start_year >= 2019
        GROUP BY 1
        ORDER BY 1
    """).fetchall()

    for season, total, complete in rows:
        pct = 100 * complete / total

        print(
            f"{season}: "
            f"{complete:,}/{total:,} "
            f"({pct:.2f}%)"
        )

    print("\n=== SAMPLE TOP-FIVE PLAYERS ===")

    rows = con.execute("""
        SELECT
            team_name,
            player_id,
            first_name,
            last_name,
            raw_minutes,
            minutes_rank,
            points,
            assists,
            rebounds
        FROM player_game_top5
        WHERE game_id = '22500001'
        ORDER BY team_id, minutes_rank
    """).fetchall()

    for row in rows:
        print(row)

    print("\nTop-five player tables created successfully!")

finally:
    con.close()
