import numpy as np
import pandas as pd
from market_lab.backtest import add_closing_line_signals

def test_closing_movement_only_at_exact_same_spread():
    b = pd.DataFrame([{'game_id':'1','market':'spreads','selection':'home','line':-5.5,'market_no_vig':.5},
                      {'game_id':'1','market':'spreads','selection':'away','line':5.5,'market_no_vig':.5},
                      {'game_id':'1','market':'h2h','selection':'home','line':np.nan,'market_no_vig':.5}])
    closing = pd.DataFrame([
        {'game_id':'1','market':'spreads','selection':'home','line':-6.5,'american_odds':-110},
        {'game_id':'1','market':'spreads','selection':'away','line':6.5,'american_odds':-110},
        {'game_id':'1','market':'h2h','selection':'home','line':np.nan,'american_odds':-120},
        {'game_id':'1','market':'h2h','selection':'away','line':np.nan,'american_odds':100},
    ])
    out=add_closing_line_signals(b,closing)
    assert out.has_comparable_close.sum()==1
    assert out.loc[out.market.eq('spreads'),'closing_fair_probability_move'].isna().all()
    assert out.loc[out.market.eq('h2h'),'closing_fair_probability_move'].iloc[0] > 0
