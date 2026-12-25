"""Ranking and threshold metrics for wash-window detection."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def roc_auc(y: np.ndarray, scores: np.ndarray) -> float:
    return float(roc_auc_score(np.asarray(y, dtype=int), np.asarray(scores, dtype=float)))


def pr_auc(y: np.ndarray, scores: np.ndarray) -> float:
    return float(average_precision_score(np.asarray(y, dtype=int), np.asarray(scores, dtype=float)))


def confusion_at(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    y = np.asarray(y, dtype=int)
    s = np.asarray(scores, dtype=float)
    pred = s >= threshold
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    n = len(y)
    return {
        "threshold": round(float(threshold), 6),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "fpr": round(fp / (fp + tn), 4) if (fp + tn) else 0.0,
        "alerts": int(pred.sum()),
        "alert_rate": round(float(pred.sum()) / n, 4) if n else 0.0,
    }


def best_f1_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    """F1-optimal threshold on the supplied (training) scores; ties -> lower cut."""
    s = np.asarray(scores, dtype=float)
    best_t, best_f1 = None, -1.0
    for t in np.unique(np.round(s, 6)):
        c = confusion_at(y, s, float(t))
        if c["f1"] > best_f1 + 1e-12 or (
            abs(c["f1"] - best_f1) <= 1e-12 and (best_t is None or t < best_t)
        ):
            best_f1 = c["f1"]
            best_t = float(t)
    return float(best_t if best_t is not None else 1.0)


def fpr_threshold(y: np.ndarray, scores: np.ndarray, target_fpr: float = 0.05) -> float:
    """Score cut whose clean-window (y=0) false-positive rate on the supplied split is target_fpr."""
    y = np.asarray(y, dtype=int)
    s = np.asarray(scores, dtype=float)
    clean = s[y == 0]
    if len(clean) == 0:
        return float(np.max(s)) + 1.0
    return float(np.quantile(clean, 1.0 - target_fpr))


def summary_at(y: np.ndarray, scores: np.ndarray, thresholds: dict) -> dict:
    out = {
        "roc_auc": round(roc_auc(y, scores), 4),
        "pr_auc": round(pr_auc(y, scores), 4),
        "thresholds": {k: round(float(v), 6) for k, v in thresholds.items()},
    }
    for name, t in thresholds.items():
        out[name] = confusion_at(y, scores, float(t))
    return out
