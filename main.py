"""Run the full Backtest Overfitting Detector pipeline."""

from collections import Counter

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


if __name__ == "__main__":
    main()
