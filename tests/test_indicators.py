"""Indicator maths: Benford, round lots, entropy/duplicates, self-match, window aggregation."""
import numpy as np
import pandas as pd
import pytest

from src.indicators import (
    BENFORD_PROBS,
    ROUND_QTY_LADDER,
    benford_stats,
    duplicate_size_share,
    first_digits,
    is_round_lot,
    mantissas,
    nearest_round_lot,
    round_lot_share,
    self_match_rate,
    shannon_entropy,
    window_indicators,
)


def _benford_sample(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    digits = rng.choice(np.arange(1, 10), size=n, p=BENFORD_PROBS)
    frac = rng.uniform(0.1, 0.9, size=n)
    k = rng.integers(0, 4, size=n)
    return (digits + frac) * (10.0 ** k)


def test_first_digits_and_mantissa_boundaries():
    assert first_digits([0.25, 1.0, 9.99, 1000.0, 0.00045]).tolist() == [2, 1, 9, 1, 4]
    assert first_digits([1000.0, 0.001, 10.0, 0.1, 100.0]).tolist() == [1, 1, 1, 1, 1]
    assert first_digits([9.999999]).tolist() == [9]
    assert first_digits([0.0, -3.0, np.nan]).tolist() == []
    m = mantissas([0.25, 1.0, 9.99, 1000.0])
    assert np.all((m >= 1.0) & (m < 10.0))
    assert np.allclose(m, [2.5, 1.0, 9.99, 1.0])


def test_benford_chi2_and_mad_benford_vs_non_benford():
    ben = benford_stats(_benford_sample(20000, seed=1))
    assert ben["n"] == 20000
    assert ben["chi2"] < 30.0  # df=8; good fit
    assert ben["mad"] < 0.02

    rng = np.random.default_rng(2)
    n = 5000
    vals = (9 + rng.uniform(0.1, 0.9, size=n)) * (10.0 ** rng.integers(0, 3, size=n))
    non = benford_stats(vals)
    assert non["n"] == n
    assert non["chi2"] > 1000.0  # all first digits are 9
    assert non["mad"] > 0.15
    assert benford_stats(np.array([])) == {"n": 0, "chi2": 0.0, "mad": 0.0}


def test_round_lot_classification_and_ladder():
    ladder = np.array(ROUND_QTY_LADDER)
    assert is_round_lot(ladder).all()
    assert round_lot_share(ladder) == pytest.approx(1.0)
    nonround = np.array([0.15, 0.3, 0.75, 1.2, 3.3, 7.5, 31.121, 123.45])
    assert not is_round_lot(nonround).any()
    assert round_lot_share(np.array([1.0, 0.15, 2.5, 3.3])) == pytest.approx(0.5)
    assert round_lot_share(np.array([])) == 0.0


def test_nearest_round_lot_in_log_space():
    assert nearest_round_lot(30) == 25.0
    assert nearest_round_lot(40) == 50.0
    assert nearest_round_lot(0.3) == 0.25
    assert nearest_round_lot(12000) == 10000.0
    assert nearest_round_lot(-1) == ROUND_QTY_LADDER[0]
    assert nearest_round_lot(100.0) == 100.0


def test_entropy_and_duplicate_share():
    assert shannon_entropy(np.ones(10)) == pytest.approx(0.0)
    assert shannon_entropy(np.arange(1, 11, dtype=float)) == pytest.approx(1.0)
    assert shannon_entropy(np.array([5.0])) == 0.0
    vals = np.array([1, 1, 1, 1, 1, 2, 3, 4, 5, 6], dtype=float)
    assert duplicate_size_share(vals, min_count=5) == pytest.approx(0.5)
    assert duplicate_size_share(vals, min_count=2) == pytest.approx(0.5)
    assert duplicate_size_share(np.arange(10, dtype=float), min_count=5) == 0.0
    assert duplicate_size_share(np.array([])) == 0.0


def test_self_match_rate_alternating_same_size():
    ts = np.arange(0, 8000, 1000, dtype=np.int64)
    sides = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    same = np.full(8, 5.0)
    assert self_match_rate(ts, sides, same) == pytest.approx(1.0)
    assert self_match_rate(ts, sides, np.arange(8, dtype=float) + 1) == pytest.approx(0.0)
    assert self_match_rate(ts, np.ones(8, dtype=int), same) == pytest.approx(0.0)
    assert self_match_rate(ts, sides, same, max_gap_ms=500) == pytest.approx(0.0)
    # unsorted input is handled
    order = np.array([3, 0, 7, 1, 5, 2, 6, 4])
    assert self_match_rate(ts[order], sides[order], same[order]) == pytest.approx(1.0)
    # exact 2 s boundary counts, 2.001 s does not
    assert self_match_rate(np.array([0, 2000]), np.array([1, 0]), np.array([5.0, 5.0])) == 1.0
    assert self_match_rate(np.array([0, 2001]), np.array([1, 0]), np.array([5.0, 5.0])) == 0.0


def test_window_indicators_on_balanced_flat_synthetic_window():
    df = pd.DataFrame(
        {"ts_ms": [0, 1000, 2000, 3000], "price": [10.0] * 4,
         "qty": [1.0, 2.0, 4.0, 5.0], "taker_buy": [1, 0, 0, 1]}
    )
    out = window_indicators(df)
    assert out["n_trades"] == 4 and out["n_buy"] == 2
    assert out["quote_volume"] == pytest.approx(120.0)
    assert out["abs_return"] == pytest.approx(0.0)
    # buy qty 1+5 = sell qty 2+4 = 6 -> balanced
    assert out["ofi"] == pytest.approx(0.0) and out["ofi_abs"] == pytest.approx(0.0)
    assert out["flow_price_decoupling"] == pytest.approx(1.0)
    assert out["volume_price_ratio"] == pytest.approx(120.0 / 0.002)
    assert out["round_lot_share"] == pytest.approx(0.75)  # 1, 2, 5 round; 4 is not
    assert out["size_entropy"] == pytest.approx(1.0)
    assert out["duplicate_size_share"] == pytest.approx(0.0)
    assert out["self_match_rate"] == pytest.approx(0.0)
    for key in ("benford_chi2", "benford_mad", "high", "low", "first_price", "last_price"):
        assert np.isfinite(out[key])


def test_window_indicators_price_move_and_imbalance():
    df = pd.DataFrame(
        {"ts_ms": [0, 1000, 2000, 3000], "price": [10.0, 10.0, 11.0, 11.0],
         "qty": [1.0, 1.0, 1.0, 1.0], "taker_buy": [1, 1, 0, 0]}
    )
    out = window_indicators(df)
    assert out["quote_volume"] == pytest.approx(42.0)
    assert out["abs_return"] == pytest.approx(np.log(1.1))
    assert out["ofi"] == pytest.approx((20.0 - 22.0) / 42.0)
    expected_dec = (1 - abs((20.0 - 22.0) / 42.0)) * (1 - min(1.0, np.log(1.1) / 0.01))
    assert out["flow_price_decoupling"] == pytest.approx(expected_dec)
    assert out["volume_price_ratio"] == pytest.approx(42.0 / (np.log(1.1) + 0.002))
