"""Does the DSR give the right verdict on data where we KNOW the truth?"""

import numpy as np
import pandas as pd

from src.stats import dsr_report, sharpe_daily
from tests.synthetic import noise_prices, planted_momentum_prices, run_pipeline

THRESHOLD = 0.95


def test_pure_noise_usually_fails_dsr():
    """1000 random rules on a random walk: the best rule looks good only by luck.
    The DSR should reject it in (almost) every case."""
    dsrs = np.array([run_pipeline(noise_prices(seed=1000 + s))["dsr"] for s in range(20)])
    assert (dsrs >= THRESHOLD).mean() <= 0.10


def test_noise_best_rule_still_looks_significant_alone():
    """The trap the project is about: alone, the best noise rule often looks
    'significant' (P(true Sharpe > 0) is high), but the DSR says no."""
    reps = [run_pipeline(noise_prices(seed=1000 + s)) for s in range(5)]
    assert np.mean([r["psr_vs_zero"] for r in reps]) > 0.9
    assert all(r["dsr"] < THRESHOLD for r in reps)


def test_independent_noise_strategies_rarely_pass():
    """No rules at all: 100 independent noise strategies, pick the best."""
    passed = 0
    for s in range(200):
        trials = pd.DataFrame(np.random.default_rng(s).normal(0, 0.01, (2000, 100)))
        sr = sharpe_daily(trials)
        passed += dsr_report(trials[sr.idxmax()], sr)["dsr"] >= THRESHOLD
    assert passed / 200 <= 0.05


def test_strong_edge_passes_dsr():
    """999 noise strategies + 1 strategy with a strong real edge
    (daily Sharpe 0.2, about 3.2 per year). The edge must be found and pass."""
    for s in range(10):
        rng = np.random.default_rng(s)
        trials = pd.DataFrame(rng.normal(0, 0.01, (2261, 1000)))
        trials[0] = rng.normal(0.2 * 0.01, 0.01, 2261)  # the real edge
        sr = sharpe_daily(trials)
        assert sr.idxmax() == 0
        assert dsr_report(trials[0], sr)["dsr"] >= THRESHOLD


def test_limit_shared_edge_inflates_sr0():
    """A KNOWN LIMIT, not a feature.

    We plant a real 60-day momentum edge in the prices. Many rules share it
    (trend rules win, mean-reversion rules lose), so the std of ALL trial
    Sharpes becomes large, and SR0 = std * 3.25 grows above the best Sharpe.
    Result: the DSR rejects a real edge. The formula assumes the trials are
    noise; here they are not.
    """
    rep = run_pipeline(planted_momentum_prices(seed=3000))
    assert rep["sharpe_annual"] > 1.5      # the edge is real and strong
    assert rep["psr_vs_zero"] > 0.99       # alone it is clearly significant
    assert rep["sr0_annual"] > rep["sharpe_annual"]
    assert rep["dsr"] < THRESHOLD
