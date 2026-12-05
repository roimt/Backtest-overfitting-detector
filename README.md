# Backtest Overfitting Detector

This project checks if a trading strategy is good or just lucky.

If you test 1,000 random trading rules, the best one can look great **only by luck**.
This project shows this on 10 years of real SPY data, and then checks the best rule
with the **Deflated Sharpe Ratio (DSR)** from Bailey and López de Prado (2014).

![Histogram of the annual Sharpe ratio of 1000 random rules](results/sharpe_hist.png)

**Short answer:** the best of 1000 random rules has an annual Sharpe of **0.68**.
The expected best Sharpe of 1000 rules *under pure luck* is **0.67**. So the best rule
is exactly as good as luck predicts. Alone, it looks 99.6% "significant", but its
DSR is only **0.51** (we need 0.95). **Verdict: not a real edge.**

---

## How it works

| Stage | File | What it does |
|---|---|---|
| 1. Data | `src/data.py` | Downloads daily SPY prices (2016-12-01 to 2026-11-30, adjusted for dividends and splits) with yfinance and saves them to `data/spy.csv`. Later runs read the CSV, so results are reproducible. |
| 2. Rules | `src/rules.py` | Makes 1000 **different** random rules with a fixed seed (42). Three types: moving-average cross, momentum, mean reversion. Each rule gives a position every day: +1 (long), −1 (short) or 0. |
| 3. Backtest | `src/backtest.py` | Uses **yesterday's** position for today's return (no look-ahead) and pays a cost for every trade. All rules are tested on the same 2261 days. |
| 4. Metrics | `src/stats.py` | Sharpe ratio (daily and annual), skew, kurtosis. |
| 5. DSR | `src/stats.py` | Expected maximum Sharpe under noise (SR0), then the DSR of the best rule. |
| 6. Report | `src/report.py` | Histogram (`results/sharpe_hist.png`), table of all rules (`results/rule_stats.csv`), final numbers (`results/dsr_report.json`). |
| 7. Tests | `tests/` | 36 pytest tests (see below). |

### The rules

| Type | Random parameters | Position |
|---|---|---|
| `ma_cross` | fast window 5–50, slow window fast+10 to 250 | +1 if fast average > slow average, else −1 |
| `momentum` | lookback 5–250 days | +1 if price went up over the lookback, else −1 |
| `mean_reversion` | window 5–100, threshold 0.5–2.5 | z = (price − average) / std. Short if z > threshold, long if z < −threshold, else 0 |

For mean reversion, the threshold is kept below `0.9 × (n−1)/√n`. With `n` prices,
|z| can never be bigger than `(n−1)/√n` (Samuelson's inequality). Without this,
some rules could never trade.

---

## Formulas

**Backtest** (position `pos[t]` is decided at the close of day `t`):

```
strategy_return[t] = pos[t-1] * market_return[t]  -  cost * |pos[t-1] - pos[t-2]|
```

`cost` = 0.0005 (5 basis points per unit traded; +1 → −1 costs 0.10%).
We start with no position, so every rule also pays to enter.

**Sharpe ratio** (risk-free rate = 0):

```
SR_daily  = mean(daily returns) / std(daily returns)
SR_annual = SR_daily * sqrt(252)
```

**Skew and kurtosis:** `scipy.stats.skew` and `scipy.stats.kurtosis(fisher=False)`.
We use **normal kurtosis**: a normal distribution has kurtosis **3** (not 0).

**Expected maximum Sharpe under noise (SR0).** If all N rules were pure noise,
the best one would still have about this Sharpe:

```
SR0 = std(daily Sharpes of all trials) * ( (1 - g) * Z(1 - 1/N)  +  g * Z(1 - 1/(N*e)) )
```

where `g = 0.5772` (Euler–Mascheroni constant), `Z = norm.ppf`, `e = 2.718...`.

**Deflated Sharpe Ratio** of the best rule (`sr`, `skew`, `kurt` of the best rule,
`T` = number of days):

```
DSR = norm.cdf( (sr - SR0) * sqrt(T - 1) / sqrt(1 - skew*sr + (kurt - 1)/4 * sr**2) )
```

`sr` and `SR0` are **daily** Sharpe ratios, because `T` counts days.
DSR is the probability that the true Sharpe is above SR0. We believe the rule
only if **DSR ≥ 0.95**.

With `SR0 = 0` this is the *Probabilistic Sharpe Ratio* (PSR): the probability
that the true Sharpe is above zero, for a rule tested **alone**.

---

## Results (SPY, 2017-11-30 to 2026-11-30, T = 2261 days)

| | Annual Sharpe | Daily Sharpe |
|---|---|---|
| Average of 1000 rules | 0.072 | 0.0045 |
| **Best rule:** `mean_reversion(window=30, threshold=2.47)` | **0.677** | 0.0427 |
| **Expected max under noise (SR0), N = 1000** | **0.671** | 0.0423 |
| Buy-and-hold SPY (same days, same cost) | 0.778 | 0.0490 |

| Check on the best rule | Value |
|---|---|
| P(true Sharpe > 0), tested alone (PSR) | 0.996 → looks great |
| **Deflated Sharpe Ratio** | **0.510 → FAIL** (need 0.95) |

By rule type:

| Type | Rules | Mean annual Sharpe | Best annual Sharpe |
|---|---|---|---|
| MA cross | 398 | 0.147 | 0.484 |
| Momentum | 198 | 0.107 | 0.486 |
| Mean reversion | 404 | −0.019 | 0.677 |

**What we learn:**

1. **The best rule is luck.** Its Sharpe (0.677) is almost the same as SR0 (0.671),
   the Sharpe we expect from the best of 1000 noise rules.
2. **Alone it looks significant, after many trials it is not.** PSR = 0.996, DSR = 0.51.
   This is the whole point of the project.
3. **The best rule depends on a few days.** It is in the market only 4.4% of days.
   It buys after big crashes. Its top 5 days (March 2020, December 2018, April 2025)
   give 84% of its total return. Without those 5 days its annual Sharpe falls from
   0.68 to 0.18. This is why its skew (13) and kurtosis (289) are so large.
4. **Simple buy-and-hold (0.78) beats all 1000 rules.** On average the rules lose
   because they go short in a rising market and pay trading costs.

### Is N = 1000 correct? (correlated rules)

The DSR formula assumes the N trials are **independent**. Our rules are not:
`ma_cross(40, 181)` and `ma_cross(42, 185)` are almost the same rule. On our data,
14 principal components explain 90% of the variance of all 1000 rule returns.
So the *effective* number of independent trials is much smaller than 1000,
and N = 1000 makes the DSR too strict.

The verdict does not depend on this. The best rule fails even with a small N:

| N | SR0 (annual) | DSR |
|---|---|---|
| 10 | 0.325 | 0.918 |
| 100 | 0.522 | 0.730 |
| 1000 | 0.671 | 0.510 |

---

## Tests

```bash
.venv/bin/python -m pytest
```

36 tests, about 7 seconds. The most important ones:

- **No look-ahead.** If we change all prices after day k, positions **and** returns
  up to day k must stay the same. A "cheating" signal that knows today's return
  must earn nothing.
- **Pure noise usually fails DSR.** 1000 rules on 20 random walks: at most 10%
  may pass (in practice 0%).
- **A strong edge passes DSR.** One strategy with an annual Sharpe of about 3.2
  among 999 noise strategies passes in all 10 seeds.
- **The paper's example.** We reproduce SR0 = 0.1132 and DSR = 0.9004 from
  Bailey and López de Prado (2014).

The tests were checked by adding 5 bugs on purpose (look-ahead in the backtest,
look-ahead in a rule, a centered moving average, excess kurtosis, annual Sharpe
inside the DSR). Every bug makes at least one test fail.

---

## Limits

1. **Correlated trials.** N = 1000 is bigger than the real number of independent
   trials (see above). The DSR is too strict here.
2. **A shared real edge can be rejected.** SR0 uses the std of the Sharpe ratios of
   *all* trials and assumes they are noise. If many rules share a real edge (trend
   rules win and mean-reversion rules lose), this std grows and SR0 grows with it.
   In a test with a planted 60-day momentum edge, the best rule had an annual Sharpe
   of 2.79 (PSR = 1.00), but SR0 was 6.24, so the DSR was 0.00 → FAIL
   (`tests/test_dsr_scenarios.py::test_limit_shared_edge_inflates_sr0`).
   A better SR0 would use the std of Sharpe ratios on data **without** any edge
   (for example, shuffled returns).
3. **Noise is assumed to have mean Sharpe 0.** Our rules have a mean annual Sharpe
   of +0.07, partly because they are long a rising market most of the time.
4. **The DSR is conservative under pure noise.** SR0 is the *expected* maximum, so
   the best noise rule is usually near SR0 and its DSR is near 0.5. False positives
   are much rarer than 5%.
5. **Simple backtest.** We trade at the same close price that gives the signal
   (a little optimistic). The cost model is a flat 5 bps. Short-selling fees,
   interest on cash and taxes are ignored.
6. **One asset, one period, no out-of-sample test.** Results are for SPY in
   2017–2026 only.

---

## How to run

Tested with **Python 3.13** on macOS. (On Windows, use `.venv\Scripts\python` instead of `.venv/bin/python`.)

```bash
# 1. Create the virtual environment and install packages
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Run the full pipeline (uses data/spy.csv; downloads it if missing)
.venv/bin/python main.py

# 3. Run the tests
.venv/bin/python -m pytest
```

Outputs go to `results/`. To download fresh data, delete `data/spy.csv`
(or call `get_prices(refresh=True)`).

## Project structure

```
├── main.py              # runs all stages and prints the results
├── src/
│   ├── data.py          # Stage 1: download / load SPY prices
│   ├── rules.py         # Stage 2: random rules -> daily positions
│   ├── backtest.py      # Stage 3: positions -> daily returns (no look-ahead, costs)
│   ├── stats.py         # Stage 4-5: Sharpe, skew, kurtosis, SR0, DSR
│   └── report.py        # Stage 6: histogram and result files
├── tests/               # Stage 7: pytest tests and synthetic data helpers
├── data/spy.csv         # cached prices
├── results/             # histogram, per-rule table, DSR numbers
└── requirements.txt
```

## Reference

Bailey, D. H., and López de Prado, M. (2014). *The Deflated Sharpe Ratio: Correcting
for Selection Bias, Backtest Overfitting, and Non-Normality.*
The Journal of Portfolio Management, 40(5), 94–107.
