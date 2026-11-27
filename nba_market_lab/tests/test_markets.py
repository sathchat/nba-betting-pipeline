import math
import pytest
from market_lab.markets import (american_profit, implied_probability, no_vig_probability,
    settle, integer_score_probabilities, bet_probabilities, expected_units)

def test_american_odds():
    assert american_profit(-110)==pytest.approx(100/110)
    assert american_profit(+150)==pytest.approx(1.5)
    assert implied_probability(-110)==pytest.approx(110/210)
    assert no_vig_probability(-110,-110)==pytest.approx(.5)
    with pytest.raises(ValueError):american_profit(-50)

def test_settlement_and_pushes():
    assert settle("h2h","home",None,110,100)==1
    assert settle("h2h","away",None,110,100)==-1
    assert settle("spreads","home",-5.5,110,100)==1
    assert settle("spreads","away",+5.5,110,100)==-1
    assert settle("spreads","home",-10,110,100)==0
    assert settle("spreads","away",+10,110,100)==0
    assert settle("totals","over",210,110,100)==0
    assert settle("totals","under",209.5,110,100)==-1
    assert settle("totals","over",209.5,110,100)==1

def test_symmetry_and_integer_pushes():
    pw,pu,pl = integer_score_probabilities(7,12,7,"over")
    assert pw == pytest.approx(pl,abs=1e-9)
    assert pu > 0
    assert pw+pu+pl == pytest.approx(1)
    a = integer_score_probabilities(7,12,7.5,"over")
    assert a[1]==0
    assert sum(a)==pytest.approx(1)

def test_both_sides_same_spread():
    home = bet_probabilities("spreads","home",-5.5,.7,7.3,230,12,19)
    away = bet_probabilities("spreads","away",+5.5,.7,7.3,230,12,19)
    assert home[0]==pytest.approx(away[2]); assert home[2]==pytest.approx(away[0])
    assert sum(home)==pytest.approx(1)

def test_expected_units_push():
    assert expected_units(.55,.40,-110)==pytest.approx(.55*100/110-.4)
