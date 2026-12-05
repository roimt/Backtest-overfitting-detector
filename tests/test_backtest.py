"""Tests for src/backtest.py - the most important one is NO LOOK-AHEAD."""

import numpy as np
import pandas as pd
import pytest

from src.backtest import backtest, buy_and_hold
from src.rules import MAX_LOOKBACK, all_positions, generate_rules
from src.stats import sharpe_daily
from tests.synthetic import noise_prices


def test_small_example_by_hand():
    prices = pd.Series([100.0, 110.0, 99.0, 99.0], index=pd.bdate_range("2020-01-01", periods=4))
    positions = pd.Series([1.0, 1.0, -1.0, -1.0], index=prices.index)
    result = backtest(positions, prices, cost=0.01, warmup=1)
    # Day 2: hold pos[1]=+1, market -10%, buy 1 unit:  -0.10 - 0.01 = -0.11
    # Day 3: hold pos[2]=-1, market   0%, trade 2 units: 0.00 - 0.02 = -0.02
    assert result.tolist() == pytest.approx([-0.11, -0.02])


def test_buy_and_hold_without_cost_equals_market():
    prices = noise_prices(seed=1)
    bh = buy_and_hold(prices, cost=0.0)
    market = prices.pct_change().loc[bh.index]
    assert np.allclose(bh.to_numpy(), market.to_numpy())


def test_cost_is_paid_only_when_position_changes():
    prices = noise_prices(seed=1)
    cost = 0.001
    diff = buy_and_hold(prices, cost=0.0) - buy_and_hold(prices, cost=cost)
    assert diff.iloc[0] == pytest.approx(cost)       # buy once on the first day
    assert np.allclose(diff.iloc[1:].to_numpy(), 0.0)  # then hold: no more cost


def test_all_rules_are_tested_on_the_same_days():
    prices = noise_prices(seed=2)
    returns = backtest(all_positions(generate_rules(200, seed=42), prices), prices)
    assert len(returns) == len(prices) - MAX_LOOKBACK - 1
    assert not returns.isna().any().any()


def test_positions_and_prices_must_have_same_dates():
    prices = noise_prices(seed=3)
    with pytest.raises(ValueError):
        backtest(pd.Series(1.0, index=prices.index[:-1]), prices)


@pytest.mark.parametrize("cut_day", [400, 1200, 2000])
def test_no_look_ahead_future_prices_do_not_change_the_past(cut_day):
    """Change every price AFTER cut_day. Results up to cut_day must stay the same.

    We check POSITIONS and RETURNS. Checking only returns is not enough:
    if a rule used tomorrow's price, pos[k-1] would use price[k], but the
    return of day k also only needs prices up to k - so returns alone
    would not show the bug.
    """
    rules = generate_rules(300, seed=42)
    prices = noise_prices(seed=4)
    changed = prices.copy()
    rng = np.random.default_rng(99)
    changed.iloc[cut_day + 1:] *= rng.uniform(0.5, 1.5, len(prices) - cut_day - 1)

    pos_before, pos_after = all_positions(rules, prices), all_positions(rules, changed)
    before, after = backtest(pos_before, prices), backtest(pos_after, changed)

    day = prices.index[cut_day]
    assert np.array_equal(pos_before.loc[:day].to_numpy(), pos_after.loc[:day].to_numpy())
    assert np.array_equal(before.loc[:day].to_numpy(), after.loc[:day].to_numpy())
    # sanity check: the future really did change
    assert not np.allclose(before.loc[day:].iloc[1:].to_numpy(), after.loc[day:].iloc[1:].to_numpy())


def test_perfect_foresight_signal_earns_nothing():
    """Give the backtest a 'cheating' signal: pos[t] = sign(today's return).

    If the backtest used pos[t] for day t (look-ahead), this would earn a huge
    Sharpe (about 0.8 per day). Because we use pos[t-1], it is just noise.
    """
    prices = noise_prices(seed=5)
    market = prices.pct_change().fillna(0.0)
    cheat = np.sign(market)

    honest = backtest(cheat, prices, cost=0.0, warmup=1)
    with_look_ahead = (cheat * market).iloc[2:]  # what a buggy backtest would do

    assert sharpe_daily(with_look_ahead) > 0.5
    assert abs(sharpe_daily(honest)) < 0.08  # about 4 standard errors of zero
