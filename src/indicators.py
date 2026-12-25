"""Hourly market-integrity indicators for wash-trading detection.

All functions are pure and deterministic; no data is fetched or transformed
beyond the arrays passed in. Used by `scripts/build_dataset.py` (window
features) and by the tests.

Indicators
----------
Benford first-digit chi-square and MAD on trade quantities (base size)
round_lot_share        share of trades whose quantity is a round decimal lot
size_entropy           Shannon entropy of trade sizes / log(n) (0..1)
duplicate_size_share   share of trades in size values occurring >= 5 times
self_match_rate        adjacent opposite-side same-size trades within 2 s
volume_price_ratio     hourly quote volume / (|log return| + 0.002)
ofi_abs                |taker-buy quote - taker-sell quote| / total quote
flow_price_decoupling  (1 - |ofi|) * (1 - min(1, |return| / 0.01))
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BENFORD_PROBS = np.array([np.log10(1.0 + 1.0 / d) for d in range(1, 10)])
ROUND_MANTISSAS = np.array([1.0, 2.0, 2.5, 5.0, 10.0])
ROUND_QTY_LADDER = [
    0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10, 20, 25, 50, 100, 200, 250, 500,
    1000, 2000, 2500, 5000, 10000, 20000, 25000, 50000, 100000, 200000,
]
E_GAP_EPS = 0.002  # 20 bps floor in volume/price-move denominator


def mantissas(values: np.ndarray) -> np.ndarray:
    """Decimal mantissa in [1, 10) for positive finite values."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x) & (x > 0)]
    if len(x) == 0:
        return np.array([], dtype=float)
    m = x / (10.0 ** np.floor(np.log10(x)))
    return np.where(m >= 10.0 - 1e-9, m / 10.0, m)


def first_digits(values: np.ndarray) -> np.ndarray:
    """First significant decimal digit (1..9)."""
    m = mantissas(values)
    if len(m) == 0:
        return np.array([], dtype=int)
    return np.clip(np.floor(m + 1e-6).astype(int), 1, 9)


def benford_stats(values: np.ndarray) -> dict:
    """First-digit Benford chi-square and mean absolute deviation (MAD)."""
    digits = first_digits(values)
    n = len(digits)
    if n == 0:
        return {"n": 0, "chi2": 0.0, "mad": 0.0}
    counts = np.bincount(digits, minlength=10)[1:].astype(float)
    obs = counts / n
    expected = n * BENFORD_PROBS
    chi2 = float(np.sum((counts - expected) ** 2 / expected))
    mad = float(np.mean(np.abs(obs - BENFORD_PROBS)))
    return {"n": n, "chi2": chi2, "mad": mad}


def is_round_lot(values: np.ndarray) -> np.ndarray:
    """True where the quantity is m * 10^k with m in {1, 2, 2.5, 5, 10}."""
    m = mantissas(values)
    if len(m) == 0:
        return np.array([], dtype=bool)
    diff = np.abs(m[:, None] - ROUND_MANTISSAS[None, :])
    return np.min(diff, axis=1) <= 1e-6


def round_lot_share(values: np.ndarray) -> float:
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals) & (vals > 0)]
    if len(vals) == 0:
        return 0.0
    return float(is_round_lot(vals).mean())


def nearest_round_lot(target: float) -> float:
    """Round lot on ROUND_QTY_LADDER closest in log space."""
    target = float(target)
    if not np.isfinite(target) or target <= 0:
        return ROUND_QTY_LADDER[0]
    arr = np.asarray(ROUND_QTY_LADDER, dtype=float)
    return float(arr[np.argmin(np.abs(np.log(arr / target)))])


def shannon_entropy(values: np.ndarray) -> float:
    """Normalized Shannon entropy of trade sizes, in [0, 1]."""
    vals = np.asarray(values, dtype=float)
    n = len(vals)
    if n <= 1:
        return 0.0
    _, counts = np.unique(np.round(vals, 8), return_counts=True)
    p = counts / n
    h = float(-np.sum(p * np.log(p)))
    return float(h / np.log(n))


def duplicate_size_share(values: np.ndarray, min_count: int = 5) -> float:
    """Share of trades whose size value occurs at least `min_count` times."""
    vals = np.asarray(values, dtype=float)
    n = len(vals)
    if n == 0:
        return 0.0
    uniq, inv, counts = np.unique(np.round(vals, 8), return_inverse=True, return_counts=True)
    repeated = counts[inv] >= min_count
    return float(repeated.mean())


def self_match_rate(
    ts_ms: np.ndarray,
    taker_buy: np.ndarray,
    qty: np.ndarray,
    max_gap_ms: int = 2000,
) -> float:
    """Adjacent opposite-side, same-size trades within max_gap_ms, per pair."""
    ts = np.asarray(ts_ms, dtype=np.int64)
    side = np.asarray(taker_buy, dtype=int)
    q = np.asarray(qty, dtype=float)
    if len(ts) < 2:
        return 0.0
    order = np.argsort(ts, kind="mergesort")
    ts, side, q = ts[order], side[order], q[order]
    gap = np.diff(ts) <= max_gap_ms
    flip = side[1:] != side[:-1]
    same = np.isclose(q[1:], q[:-1], rtol=1e-9, atol=1e-12)
    return float(np.sum(gap & flip & same) / (len(ts) - 1))


def window_indicators(trades: pd.DataFrame) -> dict:
    """Compute all hourly indicators from a trade DataFrame.

    Required columns: ts_ms, price, qty, taker_buy (1 = taker buy).
    """
    df = trades.sort_values("ts_ms", kind="mergesort")
    price = df["price"].to_numpy(dtype=float)
    qty = df["qty"].to_numpy(dtype=float)
    side = df["taker_buy"].to_numpy(dtype=int)
    ts = df["ts_ms"].to_numpy(dtype=np.int64)
    n = len(df)
    quote = price * qty
    qv = float(quote.sum())
    buy_qv = float(quote[side == 1].sum())
    sell_qv = float(quote[side == 0].sum())
    ofi = (buy_qv - sell_qv) / qv if qv > 0 else 0.0
    first_px = float(price[0]) if n else 0.0
    last_px = float(price[-1]) if n else 0.0
    abs_ret = abs(float(np.log(last_px / first_px))) if first_px > 0 and last_px > 0 else 0.0
    abs_ofi = abs(ofi)
    benford = benford_stats(qty)
    return {
        "n_trades": int(n),
        "n_buy": int(np.sum(side == 1)),
        "quote_volume": qv,
        "first_price": first_px,
        "last_price": last_px,
        "high": float(price.max()) if n else 0.0,
        "low": float(price.min()) if n else 0.0,
        "abs_return": abs_ret,
        "ofi": ofi,
        "ofi_abs": abs_ofi,
        "volume_price_ratio": qv / (abs_ret + E_GAP_EPS),
        "flow_price_decoupling": (1.0 - min(1.0, abs_ofi)) * (1.0 - min(1.0, abs_ret / 0.01)),
        "benford_chi2": benford["chi2"],
        "benford_mad": benford["mad"],
        "round_lot_share": round_lot_share(qty),
        "size_entropy": shannon_entropy(qty),
        "duplicate_size_share": duplicate_size_share(qty, min_count=5),
        "self_match_rate": self_match_rate(ts, side, qty),
    }
