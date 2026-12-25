"""Metric maths and train-only threshold helpers."""
import numpy as np
import pytest

from src.metrics import (
    best_f1_threshold,
    confusion_at,
    fpr_threshold,
    pr_auc,
    roc_auc,
    summary_at,
)


def test_auc_perfect_and_reversed():
    y = np.array([0, 0, 1, 1])
    assert roc_auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert pr_auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert roc_auc(y, np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(0.0)


def test_confusion_at_and_fpr():
    y = np.array([0, 1, 0, 1])
    s = np.array([0.2, 0.4, 0.6, 0.8])
    c = confusion_at(y, s, 0.5)
    assert (c["tp"], c["fp"], c["fn"], c["tn"]) == (1, 1, 1, 1)
    assert c["precision"] == pytest.approx(0.5)
    assert c["recall"] == pytest.approx(0.5)
    assert c["f1"] == pytest.approx(0.5)
    assert c["fpr"] == pytest.approx(0.5)
    assert c["alerts"] == 2 and c["alert_rate"] == pytest.approx(0.5)
    empty = confusion_at(y, s, 1.0)
    assert empty["alerts"] == 0 and empty["precision"] == 0.0 and empty["recall"] == 0.0


def test_best_f1_threshold_and_tie_break():
    y = np.array([0, 1, 1, 0])
    s = np.array([0.2, 0.8, 0.6, 0.9])
    t = best_f1_threshold(y, s)
    assert t == pytest.approx(0.6)
    c = confusion_at(y, s, t)
    assert c["f1"] == pytest.approx(0.8)

    # two thresholds give identical F1 -> lower cut chosen
    y2 = np.array([0, 1, 0, 1])
    s2 = np.array([0.2, 0.4, 0.6, 0.8])
    t2 = best_f1_threshold(y2, s2)
    assert t2 == pytest.approx(0.4)  # 0.4 and (see F1 at 0.4) is the max
    assert confusion_at(y2, s2, t2)["f1"] == pytest.approx(0.8)


def test_fpr_threshold_uses_only_clean_scores():
    clean = np.linspace(0.0, 0.99, 100)
    y = np.concatenate([np.zeros(100, dtype=int), [1]])
    s = np.concatenate([clean, [0.995]])
    t = fpr_threshold(y, s, 0.05)
    assert t == pytest.approx(np.quantile(clean, 0.95))
    assert np.mean(clean >= t) == pytest.approx(0.05)
    # test split clean scores do not influence a threshold computed on train
    y2 = np.concatenate([np.zeros(100, dtype=int), [1]])
    s2 = np.concatenate([clean, [0.995]])
    assert fpr_threshold(y, s, 0.05) == pytest.approx(fpr_threshold(y2, s2, 0.05))
    # a split with no clean windows has no finite cut satisfying the target
    assert fpr_threshold(np.ones(10, dtype=int), np.linspace(0, 1, 10), 0.05) > 1.0


def test_summary_at_reports_auc_and_every_threshold_block():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.4, 0.6, 0.9])
    out = summary_at(y, s, {"a": 0.5, "b": 0.8})
    assert out["roc_auc"] == pytest.approx(1.0)
    assert out["pr_auc"] == pytest.approx(1.0)
    assert out["thresholds"] == {"a": 0.5, "b": 0.8}
    for name in ("a", "b"):
        for key in ("tp", "fp", "fn", "tn", "precision", "recall", "f1", "fpr", "alerts"):
            assert key in out[name]
    assert out["a"]["recall"] == pytest.approx(1.0)
    assert out["a"]["precision"] == pytest.approx(1.0)
    assert out["b"]["precision"] == pytest.approx(1.0)
    assert out["b"]["recall"] == pytest.approx(0.5)
