
from pathlib import Path
from collections import Counter
import csv
import duckdb

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "nba.duckdb"
OUTPUT_PATH = ROOT / "data" / "quality" / "game_result_anomalies.csv"

con = duckdb.connect(str(DB_PATH), read_only=True)

try:
    print("\nAuditing historical NBA game results...")

    games = con.execute("""
        SELECT
            game_id,
            MIN(game_date) AS game_date,

            COUNT(*) AS team_count,
            COUNT(*) FILTER (WHERE is_home = TRUE) AS home_count,
            COUNT(*) FILTER (WHERE is_home = FALSE) AS away_count,

            MAX(CASE WHEN is_home THEN team_id END) AS home_id,
            MAX(CASE WHEN NOT is_home THEN team_id END) AS away_id,

            MAX(CASE WHEN is_home THEN team_name END) AS home_team,
            MAX(CASE WHEN NOT is_home THEN team_name END) AS away_team,

            MAX(CASE WHEN is_home THEN points END) AS home_score,
            MAX(CASE WHEN NOT is_home THEN points END) AS away_score,

            MAX(CASE WHEN is_home THEN opponent_points END)
                AS home_reported_opponent_score,

            MAX(CASE WHEN NOT is_home THEN opponent_points END)
                AS away_reported_opponent_score,

            MAX(CASE WHEN is_home THEN CAST(won AS INTEGER) END)
                AS home_win,

            MAX(CASE WHEN NOT is_home THEN CAST(won AS INTEGER) END)
                AS away_win,

            MAX(CASE WHEN is_home THEN opponent_id END)
                AS home_opponent_id,

            MAX(CASE WHEN NOT is_home THEN opponent_id END)
                AS away_opponent_id

        FROM regular_season_team_games
        GROUP BY game_id
        ORDER BY game_date, game_id
    """).fetchall()

    columns = [desc[0] for desc in con.description]

    issue_counts = Counter()
    anomalies = []

    for values in games:
        g = dict(zip(columns, values))
        issues = []

        if (
            g["team_count"] != 2
            or g["home_count"] != 1
            or g["away_count"] != 1
        ):
            issues.append("Invalid team structure")

        if (
            g["home_id"] is None
            or g["away_id"] is None
            or g["home_id"] == g["away_id"]
        ):
            issues.append("Invalid team IDs")

        if (
            g["home_id"] != g["away_opponent_id"]
            or g["away_id"] != g["home_opponent_id"]
        ):
            issues.append("Opponent ID mismatch")

        home_score = g["home_score"]
        away_score = g["away_score"]

        if home_score is None or away_score is None:
            issues.append("Missing final score")

        else:
            if home_score == away_score:
                issues.append("Tied final score")

            if home_score != g["away_reported_opponent_score"]:
                issues.append("Home score mismatch")

            if away_score != g["home_reported_opponent_score"]:
                issues.append("Away score mismatch")

        home_win = g["home_win"]
        away_win = g["away_win"]

        if (
            home_win not in (0, 1)
            or away_win not in (0, 1)
            or home_win + away_win != 1
        ):
            issues.append("Invalid win indicators")

        if (
            home_score is not None
            and away_score is not None
            and home_score != away_score
            and home_win in (0, 1)
            and home_win != int(home_score > away_score)
        ):
            issues.append("Winner disagrees with score")

        if issues:
            for issue in issues:
                issue_counts[issue] += 1

            g["issues"] = "; ".join(issues)
            anomalies.append(g)

    print("\n=== DATA QUALITY SUMMARY ===")
    print(f"Total games checked: {len(games):,}")
    print(f"Games with issues: {len(anomalies):,}")
    print(f"Games passing checks: {len(games) - len(anomalies):,}")

    print("\n=== ISSUES BY TYPE ===")

    for issue, count in issue_counts.most_common():
        print(f"{issue}: {count:,}")

    print("\n=== FIRST 25 PROBLEMATIC GAMES ===")

    for g in anomalies[:25]:
        print(
            f"\nGame: {g['game_id']} | {g['game_date']}"
        )
        print(
            f"{g['away_team']} {g['away_score']} @ "
            f"{g['home_team']} {g['home_score']}"
        )
        print(
            f"Home win: {g['home_win']} | "
            f"Away win: {g['away_win']}"
        )
        print(f"Issues: {g['issues']}")

    # Save complete audit for later corrections.
    if anomalies:
        OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

        with OUTPUT_PATH.open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(
                file, fieldnames=anomalies[0].keys()
            )
            writer.writeheader()
            writer.writerows(anomalies)

        print(f"\nAudit saved to: {OUTPUT_PATH}")

    print("\nGame result audit complete!")

finally:
    con.close()
