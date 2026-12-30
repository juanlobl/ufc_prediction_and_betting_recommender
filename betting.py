"""
Bet selection and stake sizing. Used by both the app and the backtest,
so what is tested is what is recommended.
"""

import json

import numpy as np

STRATEGY_PATH = "model/strategy.json"

KELLY_FRACTION = 0.25       # Quarter Kelly
MAX_STAKE = 0.05            # Cap per bet, as a share of the bankroll
MAX_EVENT_STAKE = 0.20      # Cap for all the bets of one event


def expected_value(p, odds):
    """Expected profit per unit staked."""
    return p * odds - 1


def implied_probability(odds_a, odds_b):
    """Market probability of A without the bookmaker's margin."""
    return (1 / odds_a) / (1 / odds_a + 1 / odds_b)


def kelly_stake(p, odds):
    """Fractional Kelly stake as a share of the bankroll, between 0 and MAX_STAKE."""
    return np.clip(KELLY_FRACTION * (p * odds - 1) / (odds - 1), 0, MAX_STAKE)


def cap_event(stakes):
    """Scale the stakes of one event down so that they add up to MAX_EVENT_STAKE at most."""
    stakes = np.asarray(stakes, dtype=float)
    total = stakes.sum()
    return stakes * MAX_EVENT_STAKE / total if total > MAX_EVENT_STAKE else stakes


def pick_side(p_a, odds_a, odds_b, min_ev, min_p):
    """Side with the highest EV if it passes both thresholds: 1 for A, 0 for B, -1 for no bet."""
    p_a, odds_a, odds_b = (np.asarray(x, dtype=float) for x in (p_a, odds_a, odds_b))
    ev_a, ev_b = expected_value(p_a, odds_a), expected_value(1 - p_a, odds_b)
    bet_a = (ev_a >= ev_b) & (ev_a > min_ev) & (p_a > min_p)
    bet_b = (ev_b > ev_a) & (ev_b > min_ev) & (1 - p_a > min_p)
    return np.where(bet_a, 1, np.where(bet_b, 0, -1))


def load_strategy(path=STRATEGY_PATH):
    """
    Thresholds validated by backtest.py, or None when the backtest found no edge
    (or has not been run). None means: do not bet.
    """
    try:
        with open(path, encoding="utf-8") as file:
            strategy = json.load(file)
    except FileNotFoundError:
        return None
    return strategy if strategy.get("has_edge") else None
