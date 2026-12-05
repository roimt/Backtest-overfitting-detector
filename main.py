"""Run the full Backtest Overfitting Detector pipeline."""

from collections import Counter

from src.backtest import DEFAULT_COST, backtest, buy_and_hold
from src.data import get_prices, to_returns
from src.rules import all_positions, generate_rules

N_RULES = 1000
SEED = 42


def main():
    # Stage 1: data
    prices = get_prices()
    returns = to_returns(prices)
    print(f"Prices: {len(prices)} days, {prices.index[0].date()} to {prices.index[-1].date()}")
    print(f"Daily returns: count={len(returns)}, mean={returns.mean():.6f}, std={returns.std():.6f}")

    # Stage 2: random rules -> daily positions (+1 / 0 / -1)
    rules = generate_rules(N_RULES, seed=SEED)
    positions = all_positions(rules, prices)
    print(f"Rules: {len(rules)} ({dict(Counter(r.kind for r in rules))})")
    print(f"Positions table: {positions.shape[0]} days x {positions.shape[1]} rules")

    # Stage 3: backtest (yesterday's signal, transaction costs)
    strat_returns = backtest(positions, prices, cost=DEFAULT_COST)
    bench = buy_and_hold(prices, cost=DEFAULT_COST)
    print(f"Backtest: {len(strat_returns)} days ({strat_returns.index[0].date()} to "
          f"{strat_returns.index[-1].date()}), cost {DEFAULT_COST:.2%} per unit traded")
    print(f"Mean annual return: rules {strat_returns.mean().mean() * 252:.2%}, "
          f"buy-and-hold {bench.mean() * 252:.2%}")


if __name__ == "__main__":
    main()
