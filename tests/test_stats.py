"""Tests for src/stats.py: Sharpe, moments, and the DSR math."""

import numpy as np
import pandas as pd
import pytest

from src.stats import (
    annualize_sharpe,
    deflated_sharpe,
    dsr_report,
    expected_max_sharpe,
    expected_max_z,
    probabilistic_sharpe,
    return_kurtosis,
    return_skew,
    sharpe_daily,
    summary,
)


def test_sharpe_simple_numbers():
    # mean 0.02, sample std 0.01414 -> 1.4142
    assert sharpe_daily(pd.Series([0.01, 0.03])) == pytest.approx(np.sqrt(2))


def test_sharpe_of_flat_strategy_is_zero():
    assert sharpe_daily(pd.Series(np.zeros(50))) == 0.0
    assert sharpe_daily(pd.DataFrame({"a": np.zeros(50)}))["a"] == 0.0


def test_annual_sharpe_is_daily_times_sqrt_252():
    assert annualize_sharpe(0.05) == pytest.approx(0.05 * np.sqrt(252))


def test_kurtosis_of_normal_data_is_3_not_0():
    x = pd.Series(np.random.default_rng(0).normal(size=200_000))
    assert return_kurtosis(x) == pytest.approx(3.0, abs=0.05)
    assert return_skew(x) == pytest.approx(0.0, abs=0.05)


def test_skew_sign():
    x = pd.Series(np.random.default_rng(0).exponential(size=50_000))  # long right tail
    assert return_skew(x) > 1
    assert return_skew(-x) < -1


def test_table_and_single_versions_agree():
    df = pd.DataFrame(np.random.default_rng(1).normal(0.001, 0.01, (500, 3)), columns=list("abc"))
    s = summary(df)
    for col in df.columns:
        assert s.loc[col, "sharpe_daily"] == pytest.approx(sharpe_daily(df[col]))
        assert s.loc[col, "skew"] == pytest.approx(return_skew(df[col]))
        assert s.loc[col, "kurt"] == pytest.approx(return_kurtosis(df[col]))


@pytest.mark.parametrize("n", [10, 100, 1000])
def test_expected_max_z_matches_simulation(n):
    sims = np.random.default_rng(n).standard_normal((4000, n)).max(axis=1).mean()
    assert expected_max_z(n) == pytest.approx(sims, rel=0.03)


def test_paper_example():
    """Numerical example from Bailey and Lopez de Prado (2014):
    annual SR 2.5, 5 years of daily data (T=1250, 250 days/year),
    skew -3, kurtosis 10, N=100 trials, variance of annual trial Sharpes 0.5.
    The paper gets SR0 = 0.1132 (daily) and DSR = 0.9004."""
    sr0 = np.sqrt(0.5) * expected_max_z(100) / np.sqrt(250)
    sr = 2.5 / np.sqrt(250)
    assert sr0 == pytest.approx(0.1132, abs=1e-4)
    assert probabilistic_sharpe(sr, 1250, -3, 10, sr_benchmark=sr0) == pytest.approx(0.9004, abs=1e-4)


def test_expected_max_sharpe_uses_std_of_trials():
    trials = np.random.default_rng(2).normal(0, 0.02, 500)
    assert expected_max_sharpe(trials) == pytest.approx(np.std(trials, ddof=1) * expected_max_z(500))


def test_more_trials_means_lower_dsr():
    rng = np.random.default_rng(3)
    best = pd.Series(rng.normal(0.0008, 0.01, 2000))
    trials = rng.normal(0, 0.02, 1000)
    dsrs = [dsr_report(best, trials, n_trials=n)["dsr"] for n in (2, 10, 100, 1000)]
    assert dsrs == sorted(dsrs, reverse=True)


def test_dsr_uses_daily_not_annual_sharpe():
    rng = np.random.default_rng(4)
    best = pd.Series(rng.normal(0.0008, 0.01, 2000))
    trials = rng.normal(0, 0.02, 1000)
    rep = dsr_report(best, trials)
    assert rep["sharpe_daily"] == pytest.approx(sharpe_daily(best))
    assert rep["dsr"] == pytest.approx(deflated_sharpe(best, expected_max_sharpe(trials)))


def test_bad_variance_term_raises():
    # 1 - skew*sr + (kurt-1)/4*sr^2 = 1 - 20*0.5 + 0 < 0
    with pytest.raises(ValueError):
        probabilistic_sharpe(0.5, 1000, 20, 1, sr_benchmark=0.0)
