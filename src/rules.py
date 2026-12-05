"""Stage 2: random trading rules.

A "rule" looks at prices up to today and says what position to hold:
    +1 = long (buy), -1 = short (sell), 0 = no position.

We make many rules with random parameters. None of them is "smart":
the point of the project is to see how good the best one looks only by luck.

IMPORTANT: a position computed on day t uses prices up to day t only.
The backtest (Stage 3) then uses it on day t+1, so there is no look-ahead.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

RULE_TYPES = ("ma_cross", "momentum", "mean_reversion")

# The longest window any rule can use. The backtest skips this many days
# at the start, so every rule is tested on the same days.
MAX_LOOKBACK = 250


@dataclass(frozen=True)
class Rule:
    """One trading rule: a type plus its parameters."""

    kind: str
    params: tuple  # tuple of (name, value) pairs, e.g. (("fast", 10), ("slow", 50))

    @property
    def name(self):
        args = ",".join(f"{k}={v}" for k, v in self.params)
        return f"{self.kind}({args})"

    def get(self, key):
        return dict(self.params)[key]


# ---------------------------------------------------------------------------
# 1. Make random rules
# ---------------------------------------------------------------------------

def random_rule(rng):
    """Make one random rule using the random generator rng."""
    kind = RULE_TYPES[rng.integers(len(RULE_TYPES))]

    if kind == "ma_cross":
        # Long when the fast moving average is above the slow one.
        fast = int(rng.integers(5, 50, endpoint=True))
        slow = int(rng.integers(fast + 10, MAX_LOOKBACK, endpoint=True))
        params = (("fast", fast), ("slow", slow))

    elif kind == "momentum":
        # Long if the price went up over the last `lookback` days.
        lookback = int(rng.integers(5, MAX_LOOKBACK, endpoint=True))
        params = (("lookback", lookback),)

    else:  # mean_reversion
        # If the price is far above its average, bet it comes back down.
        window = int(rng.integers(5, 100, endpoint=True))
        # With n prices, |z| can never be bigger than (n-1)/sqrt(n)
        # (Samuelson's inequality). For n=5 that is only 1.79, so a threshold
        # of 2.4 would never trigger. We keep the threshold below 90% of the max.
        max_z = (window - 1) / np.sqrt(window)
        threshold = round(float(rng.uniform(0.5, min(2.5, 0.9 * max_z))), 2)
        params = (("window", window), ("threshold", threshold))

    return Rule(kind, params)


def generate_rules(n=1000, seed=42):
    """Make n different random rules. The same seed always gives the same rules.

    We skip copies: the same rule twice is not a new trial.
    (Momentum has only 246 possible lookbacks, so it gets copies quickly.)
    """
    rng = np.random.default_rng(seed)
    rules, seen = [], set()
    for _ in range(100 * n):  # safety limit, so the loop can never run forever
        if len(rules) == n:
            break
        rule = random_rule(rng)
        if rule not in seen:
            seen.add(rule)
            rules.append(rule)
    if len(rules) < n:
        raise ValueError(f"Could only make {len(rules)} different rules, asked for {n}.")
    return rules


# ---------------------------------------------------------------------------
# 2. Turn a rule into daily positions
# ---------------------------------------------------------------------------

def _sign(values):
    """+1 for positive, -1 for negative, 0 for zero or NaN (not enough data yet)."""
    return np.sign(values).fillna(0.0)


def ma_cross_positions(prices, fast, slow):
    fast_ma = prices.rolling(fast).mean()
    slow_ma = prices.rolling(slow).mean()
    return _sign(fast_ma - slow_ma)


def momentum_positions(prices, lookback):
    past_return = prices / prices.shift(lookback) - 1
    return _sign(past_return)


def mean_reversion_positions(prices, window, threshold):
    ma = prices.rolling(window).mean()
    sd = prices.rolling(window).std()
    z = (prices - ma) / sd  # how many std the price is away from its average
    pos = pd.Series(0.0, index=prices.index)
    pos[z > threshold] = -1.0   # too high -> short
    pos[z < -threshold] = 1.0   # too low  -> long
    return pos


def rule_positions(rule, prices):
    """Positions (+1/0/-1) for one rule. Value on day t uses prices up to day t."""
    if rule.kind == "ma_cross":
        return ma_cross_positions(prices, rule.get("fast"), rule.get("slow"))
    if rule.kind == "momentum":
        return momentum_positions(prices, rule.get("lookback"))
    if rule.kind == "mean_reversion":
        return mean_reversion_positions(prices, rule.get("window"), rule.get("threshold"))
    raise ValueError(f"Unknown rule type: {rule.kind}")


def all_positions(rules, prices):
    """Positions for all rules in one table: rows = days, columns = rules."""
    columns = {f"rule_{i:04d}": rule_positions(rule, prices) for i, rule in enumerate(rules)}
    return pd.DataFrame(columns, index=prices.index)
