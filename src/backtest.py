"""Stage 3: backtest - turn positions into daily strategy returns.

Timeline for one day t:
    - At the close of day t-1 we know the signal pos[t-1] and trade to it.
    - During day t we hold pos[t-1], so we earn pos[t-1] * market_return[t].
    - Trading costs money: cost * |pos[t-1] - pos[t-2]| (the size of the trade).

So:  strategy_return[t] = pos[t-1] * r[t] - cost * |pos[t-1] - pos[t-2]|

We never use pos[t] for the return of day t. That would be look-ahead:
the signal of day t uses the close price of day t, which already
contains the return of day t.
"""

import numpy as np
import pandas as pd

from src.rules import MAX_LOOKBACK

# 5 basis points (0.05%) per unit traded. Going from +1 to -1 is 2 units = 0.10%.
DEFAULT_COST = 0.0005


def backtest(positions, prices, cost=DEFAULT_COST, warmup=MAX_LOOKBACK):
    """Daily returns of every strategy.

    positions: DataFrame (days x rules) with +1/0/-1, or a Series for one rule.
    prices:    Series of prices with the same dates.
    cost:      cost per unit of position change (0.0005 = 5 bps).
    warmup:    days at the start where rules do not have enough data yet.
               We start flat (position 0) and only trade from day `warmup`.

    Returns a DataFrame (or Series) of daily returns. The first row is the
    first day where a position is held, so every rule has the same days.
    """
    single = isinstance(positions, pd.Series)
    if single:
        positions = positions.to_frame()
    if not positions.index.equals(prices.index):
        raise ValueError("positions and prices must have the same dates.")

    pos = positions.to_numpy(dtype=float).copy()
    pos[:warmup] = 0.0  # no trading during warmup: we start with no position

    market = prices.pct_change().to_numpy()  # r[t]; r[0] is NaN

    held = np.zeros_like(pos)
    held[1:] = pos[:-1]  # held[t] = pos[t-1]  <- yesterday's signal

    trades = np.zeros_like(pos)
    trades[1:] = np.abs(held[1:] - held[:-1])  # |pos[t-1] - pos[t-2]|

    strat = held * market[:, None] - cost * trades

    # First day with a position is warmup + 1 (we buy at the close of day `warmup`).
    start = warmup + 1
    out = pd.DataFrame(strat[start:], index=prices.index[start:], columns=positions.columns)
    return out.iloc[:, 0] if single else out


def buy_and_hold(prices, cost=DEFAULT_COST, warmup=MAX_LOOKBACK):
    """Benchmark: always long (+1), on the same days as the rules."""
    always_long = pd.Series(1.0, index=prices.index, name="buy_and_hold")
    return backtest(always_long, prices, cost=cost, warmup=warmup)
