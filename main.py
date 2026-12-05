"""Run the full Backtest Overfitting Detector pipeline."""

from collections import Counter

from src.backtest import DEFAULT_COST, backtest, buy_and_hold
from src.data import get_prices, to_returns
from src.report import plot_sharpe_histogram, save_results
from src.rules import all_positions, generate_rules
from src.stats import dsr_report, summary

N_RULES = 1000
SEED = 42
DSR_THRESHOLD = 0.95  # we believe a strategy only if DSR >= 95%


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

    # Stage 4: metrics for every rule
    stats = summary(strat_returns)
    stats.insert(0, "rule", [r.name for r in rules])
    bench_stats = summary(bench).iloc[0]
    best_id = stats["sharpe_daily"].idxmax()
    best = stats.loc[best_id]
    print(f"Annual Sharpe of all rules: mean {stats.sharpe_annual.mean():.3f}, "
          f"std {stats.sharpe_annual.std():.3f}, max {stats.sharpe_annual.max():.3f}")
    print(f"Best rule: {best['rule']}  Sharpe daily {best.sharpe_daily:.4f}, "
          f"annual {best.sharpe_annual:.3f}, skew {best['skew']:.2f}, kurt {best['kurt']:.2f}")
    print(f"Buy-and-hold: Sharpe daily {bench_stats.sharpe_daily:.4f}, annual {bench_stats.sharpe_annual:.3f}")

    # Stage 5: Deflated Sharpe Ratio of the best rule (daily Sharpes inside!)
    rep = dsr_report(strat_returns[best_id], stats["sharpe_daily"], threshold=DSR_THRESHOLD)
    print(f"\nExpected max Sharpe under noise (SR0), N={rep['n_trials']}: "
          f"daily {rep['sr0_daily']:.4f}, annual {rep['sr0_annual']:.3f}")
    print(f"Best rule alone, P(true Sharpe > 0) = {rep['psr_vs_zero']:.3f}  <- looks great")
    print(f"Deflated Sharpe Ratio (DSR)         = {rep['dsr']:.3f}  -> "
          f"{'PASS' if rep['passes'] else 'FAIL'} (need >= {DSR_THRESHOLD})")
    print("Rules are correlated, so the real N is smaller. DSR for other N:")
    for n in (10, 100, 1000):
        r = dsr_report(strat_returns[best_id], stats["sharpe_daily"], n_trials=n)
        print(f"  N={n:5d}: SR0 annual {r['sr0_annual']:.3f}, DSR {r['dsr']:.3f}")

    # Stage 6: report
    rep = {"best_rule": best["rule"], **rep, "buy_and_hold_sharpe_annual": float(bench_stats.sharpe_annual)}
    out_dir = save_results(stats, rep)
    png = plot_sharpe_histogram(stats["sharpe_annual"], best.sharpe_annual, rep["sr0_annual"],
                                out_dir / "sharpe_hist.png", dsr=rep["dsr"],
                                benchmark_sharpe=bench_stats.sharpe_annual)
    print(f"\nSaved: {png}, {out_dir / 'rule_stats.csv'}, {out_dir / 'dsr_report.json'}")


if __name__ == "__main__":
    main()
