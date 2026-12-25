"""Training-split normalisation, fixed transforms, composite monotonicity/determinism."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.model import (
    INDICATOR_COLUMNS,
    MODEL_FEATURES,
    add_relative_volume,
    fit_composite,
    fit_volume_medians,
    score,
    transform_matrix,
)

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def windows():
    return pd.read_csv(ROOT / "data" / "window_indicators.csv")


def base_row():
    return pd.DataFrame(
        {
            "benford_chi2": [200.0], "benford_mad": [0.03], "round_lot_share": [0.02],
            "size_entropy": [0.85], "duplicate_size_share": [0.3], "self_match_rate": [0.001],
            "volume_price_ratio_rel": [1.0], "ofi_abs": [0.1], "flow_price_decoupling": [0.55],
        }
    )


def test_pair_medians_use_training_rows_only_and_relative_volume():
    train = pd.DataFrame(
        {"pair": ["A", "A", "A", "B", "B"], "volume_price_ratio": [1.0, 2.0, 6.0, 10.0, 30.0]}
    )
    med = fit_volume_medians(train)
    assert med == {"A": 2.0, "B": 20.0}
    df = pd.DataFrame({"pair": ["A", "B", "C"], "volume_price_ratio": [4.0, 5.0, 7.0]})
    out = add_relative_volume(df, med)
    assert out["volume_price_ratio_rel"].tolist() == [2.0, 0.25, 1.0]  # half-documented: unseen pair -> 1.0
    # a different test distribution cannot change the fitted medians
    test = pd.DataFrame({"pair": ["A", "A"], "volume_price_ratio": [100.0, 200.0]})
    assert fit_volume_medians(train) == med
    assert add_relative_volume(test, med)["volume_price_ratio_rel"].tolist() == [50.0, 100.0]


def test_transform_matrix_is_documented_and_monotone():
    base = base_row()
    M = transform_matrix(base)
    assert M.shape == (1, 9)
    assert M[0, 0] == pytest.approx(np.log1p(200.0))
    assert M[0, 1] == pytest.approx(np.log1p(3.0))
    assert M[0, 2] == pytest.approx(np.log1p(2.0))
    assert M[0, 3] == pytest.approx(0.85)
    assert M[0, 4] == pytest.approx(np.log1p(30.0))
    assert M[0, 5] == pytest.approx(np.log1p(1.0))
    assert M[0, 6] == pytest.approx(np.log1p(1.0))
    assert M[0, 7] == pytest.approx(0.1)
    assert M[0, 8] == pytest.approx(0.55)

    log_sources = [
        ("benford_chi2", 0), ("benford_mad", 1), ("round_lot_share", 2),
        ("duplicate_size_share", 4), ("self_match_rate", 5), ("volume_price_ratio_rel", 6),
    ]
    for col, idx in log_sources:
        bumped = base.copy()
        bumped[col] = bumped[col] * 2.0
        assert transform_matrix(bumped)[0, idx] > M[0, idx]

    raw_sources = [("size_entropy", 3), ("ofi_abs", 7), ("flow_price_decoupling", 8)]
    for col, idx in raw_sources:
        bumped = base.copy()
        bumped[col] = bumped[col] + 0.05
        assert transform_matrix(bumped)[0, idx] > M[0, idx]

    with pytest.raises(ValueError):
        transform_matrix(base.drop(columns=["volume_price_ratio_rel"]))


def test_composite_is_reproducible_and_monotone_in_each_feature(windows):
    train = windows[windows["date"] <= "2026-12-22"].reset_index(drop=True)
    test = windows[windows["date"] > "2026-12-22"].reset_index(drop=True)
    med = fit_volume_medians(train)
    train = add_relative_volume(train, med)
    test = add_relative_volume(test, med)

    b1 = fit_composite(train, train["injected"].to_numpy(), seed=25)
    b2 = fit_composite(train, train["injected"].to_numpy(), seed=25)
    s1, s2 = score(b1, test), score(b2, test)
    assert np.allclose(s1, s2, atol=0, rtol=0)
    assert np.all((s1 >= 0) & (s1 <= 1))
    assert set(b1["features"]) == set(MODEL_FEATURES)
    assert len(b1["coefficients"]) == 9

    sample = test.head(6).copy()
    base_scores = score(b1, sample)
    sources = [
        ("benford_chi2", "benford_chi2_log", "log"),
        ("benford_mad", "benford_mad_log", "log"),
        ("round_lot_share", "round_lot_share_log", "log"),
        ("size_entropy", "size_entropy", "bounded"),
        ("duplicate_size_share", "duplicate_size_share_log", "log"),
        ("self_match_rate", "self_match_rate_log", "log"),
        ("volume_price_ratio_rel", "volume_price_ratio_rel_log", "log"),
        ("ofi_abs", "ofi_abs", "bounded"),
        ("flow_price_decoupling", "flow_price_decoupling", "bounded"),
    ]
    any_moved = False
    for source, feature, kind in sources:
        coef = b1["coefficients"][feature]
        bumped = sample.copy()
        if kind == "log":
            bumped[source] = bumped[source] * 2.0 + 0.01
        else:
            bumped[source] = bumped[source] + 0.5 * (1.0 - bumped[source])
        new_scores = score(b1, bumped)
        if coef > 0:
            assert np.all(new_scores >= base_scores - 1e-9), feature
        elif coef < 0:
            assert np.all(new_scores <= base_scores + 1e-9), feature
        if np.max(np.abs(new_scores - base_scores)) > 1e-6:
            any_moved = True
    assert any_moved


def test_model_inputs_exclude_label_and_injection_metadata():
    metadata = {
        "injected", "injection_intensity", "episodes", "injected_trades",
        "injected_quote_volume", "injection_trade_share", "injection_volume_share",
    }
    assert set(INDICATOR_COLUMNS).isdisjoint(metadata)
    assert not any(any(word in f for word in ("inject", "label")) for f in MODEL_FEATURES)
    assert len(INDICATOR_COLUMNS) == len(MODEL_FEATURES) == 9
