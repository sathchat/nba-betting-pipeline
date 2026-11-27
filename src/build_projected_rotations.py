
from pathlib import Path
import duckdb

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "nba.duckdb"

START_SEASON = 2015

# Player must have appeared in one of the team's
# previous 7 games to be considered a candidate.
CANDIDATE_WINDOW = 7

# Individual player form uses the latest 5
# completed appearances.
PLAYER_FORM_WINDOW = 5

con = duckdb.connect(str(DB_PATH))

try:
    print("\nBuilding projected rotation features...")

    # ==========================================
    # 1. NUMBER TEAM GAMES WITHIN EACH SEASON
    # ==========================================

    print("1. Preparing historical team schedules...")

    con.execute("""
        CREATE OR REPLACE TEMP VIEW team_game_sequence AS
        SELECT
            game_id,
            game_date,
            season_start_year,
            team_id,

            ROW_NUMBER() OVER (
                PARTITION BY team_id, season_start_year
                ORDER BY game_date, game_id
            ) AS team_game_number

        FROM regular_season_team_games_corrected

        WHERE season_start_year >= 2014
    """)

    # ==========================================
    # 2. INDIVIDUAL PLAYER FORM
    # ==========================================

    print("2. Calculating individual player histories...")

    # Each row is a player's completed game.
    # The averages include that completed game,
    # but will only be joined to FUTURE dates.
    con.execute(f"""
        CREATE OR REPLACE TABLE player_form_snapshots AS

        SELECT
            p.game_id,
            p.game_date,
            p.season_start_year,
            p.team_id,
            p.player_id,
            p.first_name,
            p.last_name,

            tg.team_game_number,

            p.minutes_rank_value,

            AVG(p.minutes_rank_value) OVER w
                AS recent_minutes_5,

            AVG(p.points) OVER w
                AS recent_points_5,

            AVG(p.assists) OVER w
                AS recent_assists_5,

            AVG(p.rebounds) OVER w
                AS recent_rebounds_5,

            AVG(p.turnovers) OVER w
                AS recent_turnovers_5,

            COUNT(*) OVER w
                AS recent_player_games_5

        FROM player_games_clean p

        INNER JOIN team_game_sequence tg
            ON p.game_id = tg.game_id
           AND p.team_id = tg.team_id

        WHERE p.player_id IS NOT NULL
          AND p.minutes_rank_value > 0
          AND NOT p.requires_boxscore_review

        WINDOW w AS (
            PARTITION BY
                p.player_id,
                p.team_id,
                p.season_start_year

            ORDER BY
                p.game_date,
                p.game_id

            ROWS BETWEEN
                {PLAYER_FORM_WINDOW - 1} PRECEDING
                AND CURRENT ROW
        )
    """)

    # ==========================================
    # 3. FIND RECENTLY ACTIVE PLAYERS
    # ==========================================

    print("3. Identifying recent rotation candidates...")

    # For each upcoming team-game:
    #   1. Consider only previous team games.
    #   2. Keep only players seen in those games.
    #   3. Select each player's latest form snapshot.
    #
    # The strict date comparison prevents
    # same-day results from entering predictions.

    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE
            latest_rotation_candidates AS

        SELECT
            t.game_id,
            t.game_date,
            t.season_start_year,
            t.team_id,

            s.player_id,
            s.first_name,
            s.last_name,

            s.game_date AS last_seen_date,

            t.team_game_number
                - s.team_game_number
                AS team_games_since_seen,

            s.recent_minutes_5,
            s.recent_points_5,
            s.recent_assists_5,
            s.recent_rebounds_5,
            s.recent_turnovers_5,
            s.recent_player_games_5

        FROM team_game_sequence t

        INNER JOIN player_form_snapshots s
            ON t.team_id = s.team_id
           AND t.season_start_year
               = s.season_start_year

           AND s.team_game_number
               < t.team_game_number

           AND s.team_game_number
               >= t.team_game_number
                  - {CANDIDATE_WINDOW}

           AND s.game_date < t.game_date

        WHERE t.season_start_year >= {START_SEASON}

        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY
                t.game_id,
                t.team_id,
                s.player_id

            ORDER BY
                s.team_game_number DESC,
                s.game_id DESC
        ) = 1
    """)

    # ==========================================
    # 4. PROJECT THE TOP FIVE
    # ==========================================

    print("4. Ranking players by recent playing time...")

    con.execute("""
        CREATE OR REPLACE TABLE
            projected_rotation_players AS

        SELECT
            *,

            ROW_NUMBER() OVER (
                PARTITION BY game_id, team_id

                ORDER BY
                    recent_minutes_5 DESC NULLS LAST,
                    team_games_since_seen ASC,
                    player_id
            ) AS projected_rank

        FROM latest_rotation_candidates
    """)

    # ==========================================
    # 5. LEAKAGE AND DUPLICATE CHECKS
    # ==========================================

    print("5. Validating projected rotations...")

    invalid = con.execute("""
        SELECT COUNT(*)
        FROM projected_rotation_players

        WHERE last_seen_date >= game_date
           OR team_games_since_seen < 1
    """).fetchone()[0]

    duplicates = con.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT
                game_id,
                team_id,
                player_id

            FROM projected_rotation_players

            GROUP BY 1, 2, 3
            HAVING COUNT(*) > 1
        )
    """).fetchone()[0]

    print(f"Future or same-day histories: {invalid:,}")
    print(f"Duplicate player projections: {duplicates:,}")

    if invalid or duplicates:
        raise ValueError(
            "Projected rotation validation failed."
        )

    # ==========================================
    # 6. AGGREGATE PLAYER FORM BY TEAM
    # ==========================================

    print("6. Aggregating projected player performance...")

    con.execute("""
        CREATE OR REPLACE TABLE
            projected_rotation_team_games AS

        WITH aggregates AS (
            SELECT
                game_id,
                team_id,

                COUNT(*) AS candidate_count,

                COUNT(*) FILTER (
                    WHERE projected_rank <= 5
                ) AS projected_top5_count,

                COUNT(recent_points_5) FILTER (
                    WHERE projected_rank <= 5
                ) AS valid_points_count,

                COUNT(recent_assists_5) FILTER (
                    WHERE projected_rank <= 5
                ) AS valid_assists_count,

                COUNT(recent_rebounds_5) FILTER (
                    WHERE projected_rank <= 5
                ) AS valid_rebounds_count,

                COUNT(recent_turnovers_5) FILTER (
                    WHERE projected_rank <= 5
                ) AS valid_turnovers_count,

                SUM(recent_minutes_5) FILTER (
                    WHERE projected_rank <= 5
                ) AS top5_minutes_proxy,

                SUM(recent_points_5) FILTER (
                    WHERE projected_rank <= 5
                ) AS top5_recent_points,

                SUM(recent_assists_5) FILTER (
                    WHERE projected_rank <= 5
                ) AS top5_recent_assists,

                SUM(recent_rebounds_5) FILTER (
                    WHERE projected_rank <= 5
                ) AS top5_recent_rebounds,

                SUM(recent_turnovers_5) FILTER (
                    WHERE projected_rank <= 5
                ) AS top5_recent_turnovers,

                MAX(recent_points_5) FILTER (
                    WHERE projected_rank <= 5
                ) AS strongest_scorer_recent_points,

                AVG(recent_player_games_5) FILTER (
                    WHERE projected_rank <= 5
                ) AS top5_avg_form_sample_size,

                COUNT(*) FILTER (
                    WHERE projected_rank BETWEEN 6 AND 10
                ) AS depth_players_count,

                AVG(recent_points_5) FILTER (
                    WHERE projected_rank BETWEEN 6 AND 10
                ) AS depth_recent_points_avg

            FROM projected_rotation_players
            GROUP BY 1, 2
        )

        SELECT
            t.game_id,
            t.game_date,
            t.season_start_year,
            t.team_id,

            COALESCE(a.candidate_count, 0)
                AS rotation_candidate_count,

            COALESCE(a.projected_top5_count, 0)
                AS projected_top5_count,

            (
                COALESCE(a.projected_top5_count, 0) = 5
                AND a.valid_points_count = 5
                AND a.valid_assists_count = 5
                AND a.valid_rebounds_count = 5
                AND a.valid_turnovers_count = 5
            ) AS projected_top5_complete,

            CASE WHEN a.projected_top5_count = 5
                THEN a.top5_minutes_proxy
            END AS projected_top5_minutes_proxy,

            CASE WHEN a.projected_top5_count = 5
                     AND a.valid_points_count = 5
                THEN a.top5_recent_points
            END AS projected_top5_points_form,

            CASE WHEN a.projected_top5_count = 5
                     AND a.valid_assists_count = 5
                THEN a.top5_recent_assists
            END AS projected_top5_assists_form,

            CASE WHEN a.projected_top5_count = 5
                     AND a.valid_rebounds_count = 5
                THEN a.top5_recent_rebounds
            END AS projected_top5_rebounds_form,

            CASE WHEN a.projected_top5_count = 5
                     AND a.valid_turnovers_count = 5
                THEN a.top5_recent_turnovers
            END AS projected_top5_turnovers_form,

            CASE WHEN a.projected_top5_count = 5
                THEN a.strongest_scorer_recent_points
            END AS projected_top_scorer_form,

            CASE WHEN a.projected_top5_count = 5
                THEN a.top5_avg_form_sample_size
            END AS projected_top5_form_sample_size,

            COALESCE(a.depth_players_count, 0)
                AS rotation_depth_count,

            a.depth_recent_points_avg
                AS rotation_depth_points_form

        FROM team_game_sequence t

        LEFT JOIN aggregates a
            ON t.game_id = a.game_id
           AND t.team_id = a.team_id

        WHERE t.season_start_year >= 2015
    """)

    # ==========================================
    # 7. COMBINE WITH MODEL FEATURES V2
    # ==========================================

    print("7. Creating model_features_v3...")

    numeric_features = [
        "rotation_candidate_count",
        "projected_top5_count",
        "projected_top5_minutes_proxy",
        "projected_top5_points_form",
        "projected_top5_assists_form",
        "projected_top5_rebounds_form",
        "projected_top5_turnovers_form",
        "projected_top_scorer_form",
        "projected_top5_form_sample_size",
        "rotation_depth_count",
        "rotation_depth_points_form",
    ]

    boolean_features = [
        "projected_top5_complete",
    ]

    select_parts = ["v2.*"]

    for col in numeric_features + boolean_features:
        select_parts.append(
            f"h.{col} AS home_{col}"
        )

        select_parts.append(
            f"a.{col} AS away_{col}"
        )

    for col in numeric_features:
        select_parts.append(
            f"(h.{col} - a.{col}) AS diff_{col}"
        )

    select_sql = ",\n".join(select_parts)

    con.execute(f"""
        CREATE OR REPLACE TABLE model_features_v3 AS

        SELECT
            {select_sql}

        FROM model_features_v2 v2

        LEFT JOIN projected_rotation_team_games h
            ON v2.game_id = h.game_id
           AND v2.home_team_id = h.team_id

        LEFT JOIN projected_rotation_team_games a
            ON v2.game_id = a.game_id
           AND v2.away_team_id = a.team_id
    """)

    # ==========================================
    # 8. FINAL VALIDATION
    # ==========================================

    print("\n=== MODEL FEATURES V3 ===")

    result = con.execute("""
        SELECT
            COUNT(*) AS rows,
            COUNT(DISTINCT game_id) AS unique_games
        FROM model_features_v3
    """).fetchone()

    v2_rows = con.execute("""
        SELECT COUNT(*)
        FROM model_features_v2
    """).fetchone()[0]

    columns = con.execute("""
        SELECT COUNT(*)
        FROM information_schema.columns
        WHERE table_name = 'model_features_v3'
    """).fetchone()[0]

    print(f"Rows: {result[0]:,}")
    print(f"Unique games: {result[1]:,}")
    print(f"Total columns: {columns:,}")

    if result[0] != v2_rows or result[1] != v2_rows:
        raise ValueError(
            "V3 changed the number of games."
        )

    print("\n=== PROJECTED ROTATION COVERAGE ===")

    rows = con.execute("""
        SELECT
            season_start_year,
            COUNT(*) AS games,

            COUNT(*) FILTER (
                WHERE home_projected_top5_complete
                  AND away_projected_top5_complete
            ) AS complete_games,

            AVG(home_rotation_candidate_count)
                AS avg_home_candidates

        FROM model_features_v3

        WHERE season_start_year >= 2015

        GROUP BY 1
        ORDER BY 1
    """).fetchall()

    for season, games, complete, candidates in rows:
        print(
            f"{season}: "
            f"{complete:,}/{games:,} "
            f"({complete / games:.1%}) | "
            f"Avg. home candidates: {candidates:.1f}"
        )

    print("\nCreated tables:")
    print("  player_form_snapshots")
    print("  projected_rotation_players")
    print("  projected_rotation_team_games")
    print("  model_features_v3")

    print("\nProjected rotation features completed!")

finally:
    con.close()
