import pandas as pd
import pytest
from market_lab.source import feature_manifest,add_game_metadata

def test_manifest_delta_not_full_ranked():
    sc={
      'model_features_v3':['game_id','season_start_year','home_a','away_a','home_win'],
      'model_features_v4_ranked':['game_id','season_start_year','home_a','away_a','home_win','ranked_b'],
      'model_features_v4_structural':['game_id','season_start_year','home_a','away_a','home_win','ranked_b','struct_c'],
      'model_features_v4_experience':['game_id','season_start_year','home_a','away_a','home_win','ranked_b','struct_c','xp_d']}
    m=feature_manifest(sc)
    assert m['core']==['away_a','home_a','struct_c','xp_d']
    assert 'ranked_b' not in m['core']
    assert m['v3']==['away_a','home_a']

def test_holdout_and_suspicious_game_exclusion():
    f=pd.DataFrame({'game_id':['22400627','22400001','22500001'],
                    'season':[2024,2024,2025],'home_a':[1,2,3]})
    g=pd.DataFrame({'gameId':[22400627,22400001,22500001],
                    'gameDateTimeEst':['2025-01-10 19:00:00']*3,
                    'hometeamCity':['Boston']*3,'hometeamName':['Celtics']*3,
                    'awayteamCity':['New York']*3,'awayteamName':['Knicks']*3,
                    'homeScore':[110,110,110],'awayScore':[100,100,100]})
    out,audit=add_game_metadata(f,g)
    assert out.game_id.tolist()==['22400001']
    assert out.season.max()==2024
