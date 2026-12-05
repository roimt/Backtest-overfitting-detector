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
from scipy.stats import kurtosis, norm, skew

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


# ---------------------------------------------------------------------------
# Stage 5: Deflated Sharpe Ratio (Bailey and Lopez de Prado, 2014)
# ---------------------------------------------------------------------------
#
# Idea: if we try N strategies that are all pure noise (true Sharpe = 0),
# the BEST one still has a positive Sharpe only by luck. SR0 is the
# Sharpe we EXPECT the best one to have under noise. The DSR is the
# probability that the true Sharpe of our best strategy is above SR0.
#
# All Sharpe ratios here are DAILY (not annualized), and T is in days.

EULER_GAMMA = np.euler_gamma  # 0.5772...


def expected_max_z(n_trials):
    """Expected maximum of n_trials standard normal numbers (approximation).

    (1 - g) * Z(1 - 1/N) + g * Z(1 - 1/(N * e)),  g = 0.5772, Z = norm.ppf
    """
    if n_trials < 2:
        raise ValueError("Need at least 2 trials.")
    g = EULER_GAMMA
    return (1 - g) * norm.ppf(1 - 1 / n_trials) + g * norm.ppf(1 - 1 / (n_trials * np.e))


def expected_max_sharpe(trial_sharpes, n_trials=None):
    """SR0 = std(all trial Sharpes) * expected_max_z(N).

    trial_sharpes: DAILY Sharpe of every strategy we tried.
    n_trials:      N. Default: the number of trial Sharpes.
                   (You can pass a smaller "effective N" if trials are correlated.)
    """
    trial_sharpes = np.asarray(trial_sharpes, dtype=float)
    n = len(trial_sharpes) if n_trials is None else n_trials
    return float(np.std(trial_sharpes, ddof=1) * expected_max_z(n))


def probabilistic_sharpe(sr, T, skew_, kurt_, sr_benchmark=0.0):
    """Probability that the TRUE Sharpe is above sr_benchmark.

    norm.cdf((sr - sr_benchmark) * sqrt(T - 1) / sqrt(1 - skew*sr + (kurt - 1)/4 * sr^2))

    sr is DAILY, kurt is NORMAL kurtosis (normal = 3).
    The bottom part is the uncertainty of the Sharpe estimate: negative skew
    and fat tails (big kurt) make the estimate less reliable.
    """
    variance = 1 - skew_ * sr + (kurt_ - 1) / 4 * sr**2
    if variance <= 0:
        raise ValueError("Bad inputs: the Sharpe variance term is not positive.")
    z = (sr - sr_benchmark) * np.sqrt(T - 1) / np.sqrt(variance)
    return float(norm.cdf(z))


def deflated_sharpe(returns, sr0):
    """DSR of one strategy: probabilistic Sharpe with benchmark SR0.

    returns: daily returns of the chosen (best) strategy.
    sr0:     expected maximum Sharpe under noise, from expected_max_sharpe().
    """
    return probabilistic_sharpe(
        sr=sharpe_daily(returns),
        T=len(returns),
        skew_=return_skew(returns),
        kurt_=return_kurtosis(returns),
        sr_benchmark=sr0,
    )


def dsr_report(best_returns, trial_sharpes, n_trials=None, threshold=0.95):
    """All the numbers for the final verdict, in one dictionary."""
    sr0 = expected_max_sharpe(trial_sharpes, n_trials)
    sr = sharpe_daily(best_returns)
    T = len(best_returns)
    sk, ku = return_skew(best_returns), return_kurtosis(best_returns)
    dsr = probabilistic_sharpe(sr, T, sk, ku, sr_benchmark=sr0)
    return {
        "n_trials": len(trial_sharpes) if n_trials is None else n_trials,
        "T": T,
        "sharpe_daily": sr,
        "sharpe_annual": float(annualize_sharpe(sr)),
        "skew": sk,
        "kurt": ku,
        "sr0_daily": sr0,
        "sr0_annual": float(annualize_sharpe(sr0)),
        "psr_vs_zero": probabilistic_sharpe(sr, T, sk, ku, sr_benchmark=0.0),
        "dsr": dsr,
        "passes": dsr >= threshold,
    }
