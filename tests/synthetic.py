"""Helpers for tests: fake price data and a small pipeline runner.

We test on synthetic (fake) data because there we KNOW the truth:
pure noise has no edge, and a planted edge is real.
"""

import numpy as np
import pandas as pd

from src.backtest import DEFAULT_COST, backtest
from src.rules import all_positions, generate_rules
from src.stats import dsr_report, summary


def prices_from_returns(returns, start="2010-01-01"):
    """Turn daily returns into a price Series that starts at 100."""
    returns = np.asarray(returns, dtype=float)
    idx = pd.bdate_range(start, periods=len(returns) + 1)
    return pd.Series(100 * np.cumprod(np.r_[1.0, 1 + returns]), index=idx)


def noise_prices(seed, n_days=2511, sigma=0.01):
    """Random walk with zero drift: no rule can have a real edge here."""
    rng = np.random.default_rng(seed)
    return prices_from_returns(rng.normal(0.0, sigma, n_days))


def planted_momentum_prices(seed, n_days=2511, lookback=60, drift=0.0015, sigma=0.01):
    """Prices with a REAL edge: tomorrow's return has a small drift in the
    direction of the last `lookback` days. A momentum rule can find it.

    The edge uses only past prices, so it can be traded without look-ahead.
    """
    rng = np.random.default_rng(seed)
    p = np.empty(n_days + 1)
    p[0] = 100.0
    for t in range(1, n_days + 1):
        signal = np.sign(p[t - 1] / p[t - 1 - lookback] - 1) if t - 1 >= lookback else 0.0
        p[t] = p[t - 1] * (1 + signal * drift + rng.normal(0.0, sigma))
    return pd.Series(p, index=pd.bdate_range("2010-01-01", periods=n_days + 1))


def run_pipeline(prices, n_rules=1000, seed=42, cost=DEFAULT_COST):
    """Rules -> backtest -> stats -> DSR of the best rule (like main.py)."""
    rules = generate_rules(n_rules, seed=seed)
    returns = backtest(all_positions(rules, prices), prices, cost=cost)
    stats = summary(returns)
    best = stats["sharpe_daily"].idxmax()
    return dsr_report(returns[best], stats["sharpe_daily"])
