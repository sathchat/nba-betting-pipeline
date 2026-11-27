
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "nba.duckdb"

GAME_ID = "20400090"

con = duckdb.connect(str(DB_PATH), read_only=True)

try:
    print(f"\n=== INSPECTING GAME {GAME_ID} ===")

    rows = con.execute("""
        SELECT
            game_id,
            game_date,
            season_start_year,
            team_id,
            team_name,
            opponent_id,
            is_home,
            won,
            points,
            opponent_points
        FROM regular_season_team_games
        WHERE game_id = ?
        ORDER BY is_home DESC
    """, [GAME_ID]).fetchall()

    for row in rows:
        print(row)

    print("\n=== ORIGINAL GAME RECORD ===")

    rows = con.execute("""
        SELECT
            gameId,
            gameDate,
            hometeamName,
            awayteamName,
            homeScore,
            awayScore,
            winner,
            gameType
        FROM games
        WHERE gameId = ?
    """, [GAME_ID]).fetchall()

    for row in rows:
        print(row)

    print("\n=== ORIGINAL TEAM RECORDS ===")

    rows = con.execute("""
        SELECT
            gameId,
            teamName,
            opponentTeamName,
            home,
            win,
            teamScore,
            opponentScore
        FROM team_statistics
        WHERE gameId = ?
    """, [GAME_ID]).fetchall()

    for row in rows:
        print(row)

finally:
    con.close()
