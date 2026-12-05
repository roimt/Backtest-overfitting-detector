"""Tests for src/rules.py."""

import numpy as np

from src.rules import MAX_LOOKBACK, all_positions, generate_rules
from tests.synthetic import noise_prices


def test_same_seed_gives_same_rules():
    assert generate_rules(200, seed=1) == generate_rules(200, seed=1)


def test_different_seed_gives_different_rules():
    assert generate_rules(200, seed=1) != generate_rules(200, seed=2)


def test_all_rules_are_different():
    rules = generate_rules(1000, seed=42)
    assert len(set(rules)) == 1000


def test_all_three_types_are_used():
    kinds = {r.kind for r in generate_rules(1000, seed=42)}
    assert kinds == {"ma_cross", "momentum", "mean_reversion"}


def test_parameters_fit_the_warmup():
    """No rule may need more history than MAX_LOOKBACK days."""
    for r in generate_rules(1000, seed=42):
        params = dict(r.params)
        windows = [v for k, v in params.items() if k != "threshold"]
        assert max(windows) <= MAX_LOOKBACK
        if r.kind == "ma_cross":
            assert params["fast"] < params["slow"]


def test_mean_reversion_threshold_can_be_reached():
    """With n prices, |z| <= (n-1)/sqrt(n) (Samuelson). A higher threshold never trades."""
    for r in generate_rules(1000, seed=42):
        if r.kind == "mean_reversion":
            n = r.get("window")
            assert r.get("threshold") < (n - 1) / np.sqrt(n)


def test_positions_are_only_minus_one_zero_or_one():
    prices = noise_prices(seed=0)
    positions = all_positions(generate_rules(300, seed=42), prices)
    assert set(np.unique(positions.to_numpy())) <= {-1.0, 0.0, 1.0}


def test_every_rule_trades_after_warmup():
    prices = noise_prices(seed=0)
    positions = all_positions(generate_rules(1000, seed=42), prices)
    assert (positions.iloc[MAX_LOOKBACK:] != 0).any().all()
