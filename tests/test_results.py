"""results.json: schema, recomputation from committed CSV, invariants, chart."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.metrics import best_f1_threshold, confusion_at, fpr_threshold, pr_auc, roc_auc
from src.model import (
    INDICATOR_COLUMNS,
    add_relative_volume,
    fit_composite,
    fit_volume_medians,
    score,
)

ROOT = Path(__file__).resolve().parent.parent


def _res():
    return json.loads((ROOT / "results.json").read_text())


@pytest.fixture(scope="module")
def windows():
    return pd.read_csv(ROOT / "data" / "window_indicators.csv")


def test_schema_and_dataset_summary(windows):
    r = _res()
    for key in (
        "config", "dataset", "split", "indicators", "indicator_order",
        "best_single_indicator", "composite", "test_by_intensity_at_f1",
        "test_by_pair_at_f1", "error_analysis", "chart", "caveats",
    ):
        assert key in r
    d = r["dataset"]
    assert d["windows"] == 360 == len(windows)
    assert d["pairs"] == ["ADAUSDT", "LINKUSDT", "SOLUSDT"]
    assert d["real_trades"] == 929554
    assert d["injected_trades"] == int(windows["injected_trades"].sum())
    assert d["windows_injected"] == 129 == int(windows["injected"].sum())
    assert d["injected_rate"] == pytest.approx(round(129 / 360, 4))
    assert d["tiers"] == {"heavy": 70, "light": 59}
    assert d["episodes"] == 465
    assert d["injection_probability"] == 0.35
    assert d["realized_trade_share_by_tier"] is not None
    assert d["date_range"] == ["2026-12-20", "2026-12-24"]

    tr = r["split"]["train"]
    te = r["split"]["test"]
    assert tr == {"dates": ["2026-12-20", "2026-12-22"], "windows": 216, "injected": 79,
                  "injected_rate": round(79 / 216, 4)}
    assert te == {"dates": ["2026-12-23", "2026-12-24"], "windows": 144, "injected": 50,
                  "injected_rate": round(50 / 144, 4)}


def test_indicator_aucs_recompute_from_committed_csv(windows):
    r = _res()
    tr = windows[windows["date"] <= "2026-12-22"]
    te = windows[windows["date"] > "2026-12-22"]
    assert set(r["indicators"]) == set(INDICATOR_COLUMNS)
    assert r["indicator_order"] == INDICATOR_COLUMNS
    for col in INDICATOR_COLUMNS:
        stored = r["indicators"][col]
        tr_auc = roc_auc(tr["injected"].to_numpy(), tr[col].to_numpy(dtype=float))
        te_auc = roc_auc(te["injected"].to_numpy(), te[col].to_numpy(dtype=float))
        assert stored["train_auc"] == pytest.approx(round(tr_auc, 4), abs=1e-6)
        assert stored["test_auc"] == pytest.approx(round(te_auc, 4), abs=1e-6)
        direction = "higher_in_wash" if tr_auc >= 0.5 else "lower_in_wash"
        assert stored["direction_from_train"] == direction
        oriented = te_auc if direction == "higher_in_wash" else 1.0 - te_auc
        if direction == "higher_in_wash":
            assert stored["test_auc_oriented"] == pytest.approx(round(oriented, 4), abs=1e-4)
        else:
            # stored uses unrounded te_auc; allow tiny rounding difference
            assert stored["test_auc_oriented"] == pytest.approx(round(oriented, 4), abs=2e-4)
        assert stored["description"]

    # best single indicator is selected on train orientation only
    oriented_train = {
        col: max(v["train_auc"], 1.0 - v["train_auc"]) for col, v in r["indicators"].items()
    }
    best_name = max(oriented_train, key=oriented_train.get)
    bs = r["best_single_indicator"]
    assert bs["name"] == best_name == "round_lot_share"
    assert bs["test_auc_oriented"] == r["indicators"][best_name]["test_auc_oriented"]


def test_composite_recomputes_from_committed_csv(windows):
    r = _res()
    assert r["config"]["seed"] == 25
    train = windows[windows["date"] <= "2026-12-22"].reset_index(drop=True)
    test = windows[windows["date"] > "2026-12-22"].reset_index(drop=True)
    med = fit_volume_medians(train)
    train = add_relative_volume(train, med)
    test = add_relative_volume(test, med)
    bundle = fit_composite(train, train["injected"].to_numpy(), seed=r["config"]["seed"])
    s_tr = score(bundle, train)
    s_te = score(bundle, test)

    comp = r["composite"]
    assert set(comp["coefficients"]) == set(comp["features"]) == set(bundle["coefficients"])
    for name, coef in bundle["coefficients"].items():
        assert comp["coefficients"][name] == pytest.approx(coef, abs=1e-4)
    assert comp["intercept"] == pytest.approx(bundle["intercept"], abs=1e-4)
    assert comp["test"]["roc_auc"] == pytest.approx(round(roc_auc(test["injected"].to_numpy(), s_te), 4))
    assert comp["test"]["pr_auc"] == pytest.approx(round(pr_auc(test["injected"].to_numpy(), s_te), 4))

    thresholds = {
        "f1_train": best_f1_threshold(train["injected"].to_numpy(), s_tr),
        "train_fpr5": fpr_threshold(train["injected"].to_numpy(), s_tr, 0.05),
        "train_fpr1": fpr_threshold(train["injected"].to_numpy(), s_tr, 0.01),
    }
    assert set(comp["test"]["thresholds"]) == set(thresholds)
    for name, t in thresholds.items():
        assert comp["test"]["thresholds"][name] == pytest.approx(round(float(t), 6), abs=1e-5)
        exp = confusion_at(test["injected"].to_numpy(), s_te, float(t))
        got = comp["test"][name]
        for k in ("tp", "fp", "fn", "tn", "alerts"):
            assert got[k] == exp[k], (name, k)
        for k in ("precision", "recall", "f1", "fpr", "alert_rate"):
            assert got[k] == pytest.approx(exp[k], abs=1.5e-4), (name, k)
        # train metrics were also computed at the same threshold
        assert comp["train"][name]["alerts"] >= 0
    assert comp["test"]["train_fpr5"]["fpr"] == comp["test"]["f1_train"]["fpr"]  # thresholds close
    for key in ("f1_train", "train_fpr5", "train_fpr1"):
        assert key in comp["train"]


def test_operating_points_and_drift_finding():
    r = _res()
    comp = r["composite"]
    f1 = comp["test"]["f1_train"]
    assert f1["tp"] + f1["fn"] == 50
    assert f1["tn"] + f1["fp"] == 94
    assert f1["f1"] == pytest.approx(0.8167, abs=1e-3)
    assert f1["recall"] == pytest.approx(0.98, abs=1e-3)
    assert f1["precision"] == pytest.approx(0.70, abs=1e-3)
    assert f1["fpr"] == pytest.approx(f1["fp"] / (f1["fp"] + f1["tn"]), abs=1e-3)
    assert comp["test"]["roc_auc"] == pytest.approx(0.8966, abs=1e-3)
    assert comp["test"]["pr_auc"] == pytest.approx(0.7694, abs=1e-3)

    # train-targeted 5% FPR threshold drifted to >15% FPR out of time
    assert comp["train"]["train_fpr5"]["fpr"] == pytest.approx(0.05, abs=0.02)
    assert comp["test"]["train_fpr5"]["fpr"] > 0.15

    # stricter train-1%-FPR threshold trades recall for FPR out of time
    strict = comp["test"]["train_fpr1"]
    assert strict["fpr"] < f1["fpr"]
    assert strict["recall"] < f1["recall"]
    assert strict["fpr"] == pytest.approx(strict["fp"] / (strict["fp"] + strict["tn"]), abs=1e-3)


def test_sequence_composite_beats_every_single_indicator_on_test():
    r = _res()
    max_single = max(v["test_auc_oriented"] for v in r["indicators"].values())
    assert r["composite"]["test"]["roc_auc"] > max_single
    # negative results are part of the table
    assert r["indicators"]["volume_price_ratio"]["test_auc"] < 0.5
    assert r["indicators"]["benford_chi2"]["test_auc"] < 0.6
    assert r["indicators"]["self_match_rate"]["test_auc"] > 0.8


def test_intensity_pair_and_error_analysis_consistency():
    r = _res()
    f1 = r["composite"]["test"]["f1_train"]
    bi = r["test_by_intensity_at_f1"]
    assert bi["light"]["n"] + bi["heavy"]["n"] == 50
    assert bi["clean"]["n"] == 94
    assert bi["light"]["flagged"] + bi["heavy"]["flagged"] == f1["tp"]
    assert bi["clean"]["flagged"] == f1["fp"]
    assert bi["light"]["rate"] == pytest.approx(bi["light"]["flagged"] / bi["light"]["n"], abs=1e-4)
    assert bi["clean"]["rate"] == pytest.approx(f1["fpr"], abs=1e-4)
    assert bi["heavy"]["rate"] >= bi["light"]["rate"]

    bp = r["test_by_pair_at_f1"]
    assert set(bp) == {"SOLUSDT", "ADAUSDT", "LINKUSDT"}
    assert sum(v["windows"] for v in bp.values()) == 144
    assert sum(v["injected"] for v in bp.values()) == 50
    for v in bp.values():
        assert 0.0 <= v["recall"] <= 1.0 and 0.0 <= v["fpr"] <= 1.0

    ea = r["error_analysis"]
    assert ea["primary_threshold"] == pytest.approx(f1["threshold"], abs=1e-6)
    assert ea["test_false_negatives"] == len(ea["false_negatives"]) == f1["fn"] == 1
    assert ea["test_false_positives"] == len(ea["false_positives"]) == f1["fp"] == 21
    assert ea["train_false_positives"] >= 0
    for row in ea["false_positives"]:
        assert row["pair"] in bp
        assert 0.0 <= row["round_lot_share"] <= 1.0
        assert 0.0 <= row["self_match_rate"] <= 1.0
    for row in ea["false_negatives"]:
        assert row["injection_intensity"] in ("light", "heavy")
        assert 0.0 <= row["injection_trade_share"] <= 1.0


def test_chart_and_caveats():
    r = _res()
    chart = r["chart"]
    path = ROOT / chart["path"]
    assert path.exists() and path.stat().st_size > 1000
    svg = path.read_text()
    assert svg.lstrip().startswith("<svg") and svg.rstrip().endswith("</svg>")
    assert "Composite (logistic)" in svg
    assert "Wash-window detection" in svg
    assert f"{r['composite']['test']['roc_auc']:.3f}" in svg
    assert chart["rows"] == 10  # 1 composite + 9 indicators

    caveats = r["caveats"]
    assert len(caveats) >= 6
    joined = " ".join(caveats).lower()
    assert "synthetic" in joined and "benford" in joined and "small" in joined
