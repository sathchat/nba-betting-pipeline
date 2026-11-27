import pandas as pd
from market_lab.backtest import candidates_and_scores, summarize_bets, common_game_comparison
from market_lab.odds import load_odds,match_games,select_quotations
from pathlib import Path

SAMPLE=Path(__file__).resolve().parents[1]/"examples"/"odds_snapshot_example.json"

def test_three_markets_evaluate():
    games = pd.DataFrame([{"game_id":"999", "home_team":"Boston Celtics", "away_team":"New York Knicks",
                           "tipoff_utc":pd.Timestamp("2024-02-02T00:00:00Z")}])
    quotes,_=match_games(load_odds(SAMPLE),games)
    quotes,_=select_quotations(quotes,games,"draftkings")
    p=games.copy()
    p["season"]=2023;p["group"]="core";p["home_score"]=119;p["away_score"]=106
    p["home_win"]=1;p["home_margin"]=13;p["total_points"]=225
    p["p_home"]=.7;p["margin_pred"]=8;p["total_pred"]=229
    p["margin_sigma"]=12;p["total_sigma"]=20
    # Set to 2020+, current season 2023 okay.
    all_sides, score=candidates_and_scores(p,quotes,0)
    assert len(all_sides)==6
    assert len(score)==3
    assert all_sides.bet.sum()==3
    stats,by_year=summarize_bets(all_sides)
    assert len(stats)==3
    same,_=common_game_comparison(all_sides)
    assert len(same)==3
