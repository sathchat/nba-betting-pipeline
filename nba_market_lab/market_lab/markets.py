"""Bets, odds, discrete score settlements, and uncertainty.

The model's numeric prediction for margin is HOME - AWAY.
A spread is the selected team's *handicap*: home -5.5 means -5.5.
Total lines are combined points thresholds.
All settlement rules are for full-game NBA (including overtime).
"""
from __future__ import annotations

import math
from typing import Literal

import numpy as np
from scipy.stats import norm

Market = Literal["h2h", "spreads", "totals"]


def american_profit(odds: float) -> float:
    """Net profit on a winning $1 stake (ignores taxes/other fees)."""
    if not np.isfinite(odds) or odds == 0 or -100 < odds < 100:
        raise ValueError(f"Invalid American odds: {odds}")
    return odds / 100.0 if odds > 0 else 100.0 / abs(odds)


def implied_probability(odds: float) -> float:
    return 1.0 / (1.0 + american_profit(odds))


def no_vig_probability(odds_for: float, odds_against: float) -> float:
    a, b = implied_probability(odds_for), implied_probability(odds_against)
    if a + b < 1.0 - 1e-9:
        raise ValueError("Two-way odds imply an underround; review sportsbook pairing")
    return a / (a + b)


def settle(market: Market, selection: str, line: float | None,
           home_score: int, away_score: int) -> int:
    """Return +1 win, 0 push, -1 loss. No moneyline ties in NBA."""
    allowed = {"h2h": {"home", "away"}, "spreads": {"home", "away"},
               "totals": {"over", "under"}}
    if market not in allowed or selection not in allowed[market]:
        raise ValueError(f"Invalid market selection: {market}/{selection}")
    margin = int(home_score) - int(away_score)
    if market == "h2h":
        result = margin if selection == "home" else -margin
    elif market == "spreads":
        if line is None or not math.isfinite(float(line)):
            raise ValueError("Spread requires a finite selection-specific line")
        result = (margin if selection == "home" else -margin) + float(line)
    elif market == "totals":
        if line is None or not math.isfinite(float(line)):
            raise ValueError("Total requires a finite line")
        result = (home_score + away_score - float(line)) * (1 if selection == "over" else -1)
    else:
        raise ValueError(f"Unsupported market: {market}")
    if selection not in ("home", "away", "over", "under"):
        raise ValueError(f"Unsupported selection: {selection}")
    return int(result > 1e-9) - int(result < -1e-9)


def integer_score_probabilities(mean: float, sigma: float, threshold: float,
                                direction: str) -> tuple[float, float, float]:
    """P(win, push, loss) for integer-valued Y ~ rounded Normal(mean, sigma).

    direction='over': win Y > threshold; direction='under': win Y < threshold.
    Normal midpoint bins approximate an integer-valued distribution.
    This is a *working assumption* that must be calibrated out of sample.
    """
    if sigma <= 0 or not np.isfinite(sigma):
        raise ValueError("Sigma must be a finite positive number")
    k = math.floor(threshold)
    is_integer = abs(threshold - round(threshold)) <= 1e-9
    if is_integer:
        k = round(threshold)
        less = norm.cdf((k - 0.5 - mean) / sigma)
        equal = norm.cdf((k + 0.5 - mean) / sigma) - less
        greater = 1 - less - equal
    else:
        less = norm.cdf((k + 0.5 - mean) / sigma)
        equal = 0.0
        greater = 1 - less
    pw, pl = (greater, less) if direction == "over" else (less, greater)
    return float(pw), float(equal), float(pl)


def bet_probabilities(market: Market, selection: str, line: float | None,
                      p_home: float, predicted_margin: float,
                      predicted_total: float, margin_sigma: float,
                      total_sigma: float) -> tuple[float, float, float]:
    if market == "h2h":
        pw = p_home if selection == "home" else 1.0 - p_home
        return float(pw), 0.0, float(1.0-pw)
    if line is None:
        raise ValueError("Line is mandatory for spreads and totals")
    if market == "spreads":
        # A home -4.5 bet wins when HOME-AWAY > +4.5.
        # An away +4.5 bet wins when HOME-AWAY < +4.5.
        return integer_score_probabilities(predicted_margin, margin_sigma,
                                           -line if selection == "home" else line,
                                           "over" if selection == "home" else "under")
    if market == "totals":
        return integer_score_probabilities(predicted_total, total_sigma,
                                           line, selection)
    raise ValueError(market)


def expected_units(p_win: float, p_loss: float, american_odds: float) -> float:
    """Per $1 stake, with push probability implicitly worth $0."""
    return p_win * american_profit(american_odds) - p_loss


def realized_units(result: int, american_odds: float) -> float:
    return american_profit(american_odds) if result == 1 else (-1.0 if result == -1 else 0.0)
