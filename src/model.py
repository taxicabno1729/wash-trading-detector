"""Pair normalisation, fixed transforms and the logistic composite model."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

INDICATOR_COLUMNS = [
    "benford_chi2",
    "benford_mad",
    "round_lot_share",
    "size_entropy",
    "duplicate_size_share",
    "self_match_rate",
    "volume_price_ratio",
    "ofi_abs",
    "flow_price_decoupling",
]

MODEL_FEATURES = [
    "benford_chi2_log",
    "benford_mad_log",
    "round_lot_share_log",
    "size_entropy",
    "duplicate_size_share_log",
    "self_match_rate_log",
    "volume_price_ratio_rel_log",
    "ofi_abs",
    "flow_price_decoupling",
]

TRANSFORM_DESCRIPTION = {
    "benford_chi2_log": "log1p(benford_chi2)",
    "benford_mad_log": "log1p(benford_mad * 100)",
    "round_lot_share_log": "log1p(round_lot_share * 100)",
    "size_entropy": "size_entropy (already in [0,1])",
    "duplicate_size_share_log": "log1p(duplicate_size_share * 100)",
    "self_match_rate_log": "log1p(self_match_rate * 1000)",
    "volume_price_ratio_rel_log": "log1p(volume_price_ratio / train per-pair median)",
    "ofi_abs": "abs(ofi) as-is",
    "flow_price_decoupling": "(1-|ofi|)*(1-min(1,|return|/0.01)) as-is",
}


def fit_volume_medians(train_df: pd.DataFrame) -> dict:
    """Per-pair median of volume_price_ratio, fitted on training windows only."""
    med = train_df.groupby("pair")["volume_price_ratio"].median()
    return {str(pair): float(v) for pair, v in med.items()}


def add_relative_volume(df: pd.DataFrame, medians: dict) -> pd.DataFrame:
    out = df.copy()
    med = out["pair"].map(medians).astype(float)
    out["volume_price_ratio_rel"] = np.where(med > 0, out["volume_price_ratio"] / med, 1.0)
    return out


def transform_matrix(df: pd.DataFrame) -> np.ndarray:
    """Fixed, documented transforms; monotone in each indicator (except entropy/decoupling raw)."""
    if "volume_price_ratio_rel" not in df.columns:
        raise ValueError("volume_price_ratio_rel missing: call add_relative_volume first")
    return np.column_stack(
        [
            np.log1p(df["benford_chi2"].to_numpy(dtype=float)),
            np.log1p(df["benford_mad"].to_numpy(dtype=float) * 100.0),
            np.log1p(df["round_lot_share"].to_numpy(dtype=float) * 100.0),
            df["size_entropy"].to_numpy(dtype=float),
            np.log1p(df["duplicate_size_share"].to_numpy(dtype=float) * 100.0),
            np.log1p(df["self_match_rate"].to_numpy(dtype=float) * 1000.0),
            np.log1p(df["volume_price_ratio_rel"].to_numpy(dtype=float)),
            df["ofi_abs"].to_numpy(dtype=float),
            df["flow_price_decoupling"].to_numpy(dtype=float),
        ]
    )


def fit_composite(train_df: pd.DataFrame, y: np.ndarray, seed: int = 25) -> dict:
    """Fit scaler + logistic regression on training windows only."""
    X = transform_matrix(train_df)
    scaler = StandardScaler().fit(X)
    model = LogisticRegression(max_iter=2000, C=1.0, random_state=seed)
    model.fit(scaler.transform(X), np.asarray(y, dtype=int))
    return {
        "scaler": scaler,
        "model": model,
        "features": list(MODEL_FEATURES),
        "coefficients": {
            name: round(float(c), 4)
            for name, c in zip(MODEL_FEATURES, model.coef_[0])
        },
        "intercept": round(float(model.intercept_[0]), 4),
    }


def score(bundle: dict, df: pd.DataFrame) -> np.ndarray:
    X = bundle["scaler"].transform(transform_matrix(df))
    return bundle["model"].predict_proba(X)[:, 1].astype(float)
