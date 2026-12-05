"""Run the full Backtest Overfitting Detector pipeline."""

from src.data import get_prices, to_returns


def main():
    # Stage 1: data
    prices = get_prices()
    returns = to_returns(prices)
    print(f"Prices: {len(prices)} days, {prices.index[0].date()} to {prices.index[-1].date()}")
    print(f"Daily returns: count={len(returns)}, mean={returns.mean():.6f}, std={returns.std():.6f}")


if __name__ == "__main__":
    main()
