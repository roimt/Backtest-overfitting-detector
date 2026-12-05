"""Stage 4: performance statistics.

Sharpe ratio = mean(return) / std(return).
We use a risk-free rate of 0 (simple, and the same for every rule).

- Daily Sharpe:  computed from daily returns. The DSR formula (Stage 5)
                 needs THIS one, because T counts days.
- Annual Sharpe: daily Sharpe * sqrt(252). Easier for people to read.

Skew and kurtosis describe the shape of the returns:
- skew < 0: big losses happen more often than big gains.
- kurtosis > 3: "fat tails", extreme days happen more than in a normal
  distribution. We use NORMAL kurtosis (normal = 3), not "excess" kurtosis
  (normal = 0). In scipy this is kurtosis(fisher=False).
"""

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

TRADING_DAYS = 252


def sharpe_daily(returns):
    """Daily Sharpe ratio: mean / std (sample std, ddof=1).

    returns: Series (one strategy) or DataFrame (one column per strategy).
    A strategy that never moves (std = 0) gets Sharpe 0: no risk, no return.
    """
    mean = returns.mean()
    std = returns.std(ddof=1)
    if isinstance(returns, pd.DataFrame):
        return (mean / std.replace(0.0, np.nan)).fillna(0.0)
    return 0.0 if std == 0 else float(mean / std)


def annualize_sharpe(sr_daily, periods=TRADING_DAYS):
    """Annual Sharpe = daily Sharpe * sqrt(252)."""
    return sr_daily * np.sqrt(periods)


def return_skew(returns):
    """Skewness of returns (normal = 0)."""
    return _per_column(returns, skew(returns.to_numpy(), axis=0))


def return_kurtosis(returns):
    """Kurtosis of returns, NORMAL definition (normal = 3)."""
    return _per_column(returns, kurtosis(returns.to_numpy(), axis=0, fisher=False))


def _per_column(returns, values):
    """Give scipy's result the same shape as the input: float or Series."""
    if isinstance(returns, pd.DataFrame):
        return pd.Series(values, index=returns.columns)
    return float(values)


def summary(returns):
    """One table with all statistics: one row per strategy.

    Columns: sharpe_daily, sharpe_annual, return_annual, vol_annual,
             skew, kurt, T (number of days).
    """
    if isinstance(returns, pd.Series):
        returns = returns.to_frame()
    sr = sharpe_daily(returns)
    return pd.DataFrame({
        "sharpe_daily": sr,
        "sharpe_annual": annualize_sharpe(sr),
        "return_annual": returns.mean() * TRADING_DAYS,
        "vol_annual": returns.std(ddof=1) * np.sqrt(TRADING_DAYS),
        "skew": return_skew(returns),
        "kurt": return_kurtosis(returns),
        "T": returns.count(),
    })
