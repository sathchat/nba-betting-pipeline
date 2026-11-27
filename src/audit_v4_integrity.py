
from pathlib import Path
import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "nba.duckdb"

FINAL_TABLE = "model_features_v4_experience"
EXPECTED_GAMES = 66833
START_SEASON = 2015
RESERVED_SEASON = 2025

con = duckdb.connect(str(DB), read_only=True)

def check(label, sql):
    mismatches = con.execute(sql).fetchone()[0]
    status = "PASS" if mismatches == 0 else "FAIL"
    print(f"{status} | {label}: {mismatches:,}")

    if mismatches:
        raise ValueError(f"Integrity failure: {label}")

try:
    print("\n=== V4 FEATURE INTEGRITY AUDIT ===")

    # ==========================================
    # 1. BASIC DATA INTEGRITY
    # ==========================================

    print("\n1. Checking game identities...")

    games = con.execute(f"""
        SELECT
            COUNT(*) AS rows,
            COUNT(DISTINCT game_id) AS unique_games,
            COUNT(*) FILTER (
                WHERE season_start_year = ?
            ) AS reserved_test_games
        FROM {FINAL_TABLE}
    """, [RESERVED_SEASON]).df().iloc[0]

    print(f"Rows: {games['rows']:,}")
    print(f"Unique games: {games['unique_games']:,}")
    print(
        "Reserved 2025-season rows:",
        f"{games['reserved_test_games']:,}"
    )

    if (
        games["rows"] != EXPECTED_GAMES
        or games["unique_games"] != EXPECTED_GAMES
    ):
        raise ValueError("Unexpected final game count.")

    check(
        "V3 and V4 game IDs match",
        """
        SELECT COUNT(*)
        FROM (
            (SELECT game_id FROM model_features_v3
             EXCEPT
             SELECT game_id FROM model_features_v4_experience)

            UNION ALL

            (SELECT game_id FROM model_features_v4_experience
             EXCEPT
             SELECT game_id FROM model_features_v3)
        )
        """
    )

    # ==========================================
    # 2. VERIFY RANKED PLAYER LAGS
    # ==========================================

    print("\n2. Checking ranked player histories...")

    check(
        "Ranked points and Game Score lags",
        """
        WITH expected AS (
            SELECT
                game_id,
                team_id,
                ranking_method,
                player_rank,
                game_date,

                LAG(game_date) OVER w AS prior_date,
                LAG(points) OVER w AS prior_points,
                LAG(game_score) OVER w AS prior_score,
                LAG(minutes_rank_value) OVER w
                    AS prior_minutes

            FROM v4_ranked_pregame_base

            WINDOW w AS (
                PARTITION BY
                    team_id,
                    season_start_year,
                    ranking_method,
                    player_rank
                ORDER BY game_date, game_id
            )
        )

        SELECT COUNT(*)
        FROM expected e

        JOIN v4_pregame_rank_production p
          USING (
              game_id,
              team_id,
              ranking_method,
              player_rank
          )

        JOIN v4_pregame_rank_workload w
          USING (
              game_id,
              team_id,
              ranking_method,
              player_rank
          )

        WHERE p.points_lag1
                IS DISTINCT FROM e.prior_points
           OR w.game_score_lag1
                IS DISTINCT FROM e.prior_score
           OR w.minutes_rank_value_lag1
                IS DISTINCT FROM e.prior_minutes
           OR e.prior_date >= e.game_date
        """
    )

    # ==========================================
    # 3. VERIFY EXPERIENCE LAGS
    # ==========================================

    print("\n3. Checking experience histories...")

    check(
        "Career experience comes from previous game",
        """
        WITH expected AS (
            SELECT
                game_id,
                team_id,
                ranking_method,

                LAG(career_games_observed_mean)
                OVER (
                    PARTITION BY
                        team_id,
                        season_start_year,
                        ranking_method
                    ORDER BY game_date, game_id
                ) AS expected_games

            FROM v4_team_experience_completed
        )

        SELECT COUNT(*)
        FROM expected e

        JOIN v4_team_experience_pregame p
          USING (
              game_id,
              team_id,
              ranking_method
          )

        WHERE p.career_games_observed_mean_lag1
              IS DISTINCT FROM e.expected_games
        """
    )

    # ==========================================
    # 4. VERIFY STRUCTURAL FEATURE LAGS
    # ==========================================

    print("\n4. Checking structural histories...")

    check(
        "Player-count and top-three workload lags",
        """
        WITH expected AS (
            SELECT
                game_id,
                team_id,

                LAG(players_used) OVER w
                    AS prior_players,

                LAG(minutes_top3_share_proxy) OVER w
                    AS prior_top3_share

            FROM v4_structural_completed

            WINDOW w AS (
                PARTITION BY team_id, season_start_year
                ORDER BY game_date, game_id
            )
        )

        SELECT COUNT(*)
        FROM expected e

        JOIN v4_structural_pregame p
          USING (game_id, team_id)

        WHERE p.struct_players_used_lag1
                IS DISTINCT FROM e.prior_players

           OR p.struct_minutes_top3_share_proxy_lag1
                IS DISTINCT FROM e.prior_top3_share
        """
    )

    # ==========================================
    # 5. VERIFY GAME-CONTROL LAGS
    # ==========================================

    print("\n5. Checking game-control histories...")

    check(
        "Pace and biggest-lead lags",
        """
        WITH expected AS (
            SELECT
                game_id,
                team_id,

                LAG(flow_pace) OVER w
                    AS prior_pace,

                LAG(flow_biggest_lead) OVER w
                    AS prior_lead

            FROM team_game_control_raw

            WINDOW w AS (
                PARTITION BY team_id, season_start_year
                ORDER BY game_date, game_id
            )
        )

        SELECT COUNT(*)
        FROM expected e

        JOIN team_game_control_pregame p
          USING (game_id, team_id)

        WHERE p.flow_pace_lag1
                IS DISTINCT FROM e.prior_pace

           OR p.flow_biggest_lead_lag1
                IS DISTINCT FROM e.prior_lead
        """
    )

    # ==========================================
    # 6. VERIFY SEASON OPENERS
    # ==========================================

    print("\n6. Checking season-opening matchups...")

    check(
        "No current-season history at team openers",
        """
        WITH openers AS (
            SELECT
                game_id,
                team_id,

                ROW_NUMBER() OVER (
                    PARTITION BY team_id, season_start_year
                    ORDER BY game_date, game_id
                ) AS game_number

            FROM regular_season_team_games_corrected

            WHERE season_start_year >= 2015
        )

        SELECT COUNT(*)
        FROM openers o

        JOIN model_features_v4_experience m
          ON o.game_id = m.game_id

        WHERE o.game_number = 1

          AND (
              CASE WHEN o.team_id = m.home_team_id
                   THEN m.home_flow_pace_lag1
                   ELSE m.away_flow_pace_lag1
              END IS NOT NULL

              OR

              CASE WHEN o.team_id = m.home_team_id
                   THEN m.home_minutes_r1_points_lag1
                   ELSE m.away_minutes_r1_points_lag1
              END IS NOT NULL

              OR

              CASE WHEN o.team_id = m.home_team_id
                   THEN m.home_struct_players_used_lag1
                   ELSE m.away_struct_players_used_lag1
              END IS NOT NULL

              OR

              CASE WHEN o.team_id = m.home_team_id
                   THEN m.home_exp_minutes_career_games_observed_mean_lag1
                   ELSE m.away_exp_minutes_career_games_observed_mean_lag1
              END IS NOT NULL
          )
        """
    )

    # ==========================================
    # 7. DEVELOPMENT-SEASON COVERAGE
    # ==========================================

    print("\n7. Checking recent historical coverage...")

    coverage = con.execute(f"""
        SELECT
            season_start_year,
            COUNT(*) AS games,

            ROUND(
                100.0 * COUNT(home_flow_pace_lag1)
                / COUNT(*), 1
            ) AS pace_pct,

            ROUND(
                100.0 * COUNT(home_minutes_r1_points_lag1)
                / COUNT(*), 1
            ) AS ranked_pct,

            ROUND(
                100.0 * COUNT(
                    home_struct_structural_change_flag_lag1
                ) / COUNT(*), 1
            ) AS structural_pct,

            ROUND(
                100.0 * COUNT(
                    home_exp_minutes_career_games_observed_mean_lag1
                ) / COUNT(*), 1
            ) AS experience_pct

        FROM {FINAL_TABLE}

        WHERE season_start_year BETWEEN 2019 AND 2024

        GROUP BY 1
        ORDER BY 1
    """).df()

    print(coverage.to_string(index=False))

    # ==========================================
    # 8. IDENTIFY POTENTIAL LEAKAGE COLUMNS
    # ==========================================

    print("\n8. Checking model predictor names...")

    cols = [
        row[1]
        for row in con.execute(
            f"PRAGMA table_info('{FINAL_TABLE}')"
        ).fetchall()
    ]

    known_nonpredictors = {
        "game_id",
        "game_date",
        "season_start_year",
        "home_team_id",
        "away_team_id",
        "home_win",
    }

    # Names to review manually if present.
    # This is a screening check, not a complete
    # feature-provenance audit.
    risky_names = {
        "home_points",
        "away_points",
        "home_score",
        "away_score",
        "home_team_score",
        "away_team_score",
        "winning_team_id",
        "game_winner",
        "point_differential",
        "final_margin",
        "game_result",
    }

    suspicious = [
        c for c in cols
        if c.lower() in risky_names
    ]

    print(f"Total table columns: {len(cols):,}")
    print(
        "Known metadata/target fields:",
        sorted(known_nonpredictors & set(cols))
    )
    print(
        "Potential postgame outcome columns:",
        suspicious if suspicious else "None found"
    )

    if suspicious:
        print(
            "WARNING: Review these columns before "
            "passing V4 into XGBoost."
        )

    # ==========================================
    # 9. FINAL RESULT
    # ==========================================

    print("\n=== AUDIT COMPLETE ===")
    print("All tested historical lag relationships passed.")
    print(
        "These checks cover representative features; "
        "they do not certify all 6,179 columns."
    )
    print(
        "2025-season rows exist for future testing, "
        "but this script has not trained on them."
    )
    print("No database tables were modified.")

finally:
    con.close()
