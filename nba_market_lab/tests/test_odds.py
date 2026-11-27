import json
from pathlib import Path
import pandas as pd
from market_lab.odds import parse_snapshot,load_odds,match_games,select_quotations

SAMPLE = Path(__file__).resolve().parents[1]/"examples"/"odds_snapshot_example.json"

def test_normalization():
    d=parse_snapshot(json.loads(SAMPLE.read_text()))
    assert len(d)==6
    assert set(d.market)=={"h2h","spreads","totals"}
    assert set(d.selection)=={"home","away","over","under"}

def test_alignment_and_pairing():
    odds=load_odds(SAMPLE)
    games=pd.DataFrame([{"game_id":"999","home_team":"Boston Celtics","away_team":"New York Knicks",
                         "tipoff_utc":pd.Timestamp("2024-02-02T00:00:00Z")}])
    matched,audit=match_games(odds,games)
    assert len(matched)==6
    selected,audit=select_quotations(matched,games,"draftkings")
    assert len(selected)==6
    assert audit["selected_games_by_market"]=={"h2h":1,"spreads":1,"totals":1}
    stale,audit=select_quotations(matched,games,"draftkings",cutoff_minutes=180)
    assert len(stale)==0
    wrong,audit=select_quotations(matched,games,"fanduel")
    assert len(wrong)==0

def test_invalid_line_pair_rejected():
    odds=load_odds(SAMPLE)
    games=pd.DataFrame([{"game_id":"999","home_team":"Boston Celtics","away_team":"New York Knicks",
                         "tipoff_utc":pd.Timestamp("2024-02-02T00:00:00Z")}])
    odds.loc[(odds.market=="spreads")&(odds.selection=="away"),"line"]=7.5
    joined,_=match_games(odds,games)
    result,_=select_quotations(joined,games,"draftkings")
    assert "spreads" not in set(result.market)
