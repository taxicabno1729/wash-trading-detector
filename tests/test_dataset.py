"""Dataset provenance: hourly grid, labels/manifest, snapshot consistency, split."""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.indicators import is_round_lot

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
HOUR_MS = 3_600_000


@pytest.fixture(scope="module")
def windows():
    return pd.read_csv(DATA / "window_indicators.csv")


@pytest.fixture(scope="module")
def manifest():
    return json.loads((DATA / "injection_manifest.json").read_text())


@pytest.fixture(scope="module")
def snapshot():
    return pd.read_csv(DATA / "trades_snapshot.csv.gz")


def test_hourly_grid_is_complete_and_unique(windows):
    assert len(windows) == 360
    assert windows["pair"].value_counts().to_dict() == {
        "ADAUSDT": 120, "LINKUSDT": 120, "SOLUSDT": 120,
    }
    assert windows.duplicated(["pair", "window_start"]).sum() == 0
    for _, grp in windows.groupby("pair"):
        ts = pd.to_datetime(grp["window_start"], utc=True).sort_values()
        assert len(ts) == 120
        assert (ts.diff().dropna() == pd.Timedelta(hours=1)).all()
        assert ts.min() == pd.Timestamp("2026-12-20 00:00", tz="UTC")
        assert ts.max() == pd.Timestamp("2026-12-24 23:00", tz="UTC")
    assert sorted(windows["date"].unique()) == [
        "2026-12-20", "2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24",
    ]


def test_labels_tiers_and_manifest_agree(windows, manifest):
    assert windows["injected"].isin([0, 1]).all()
    injected = windows[windows["injected"] == 1]
    clean = windows[windows["injected"] == 0]
    assert len(injected) == 129 and len(clean) == 231
    assert set(injected["injection_intensity"]) == {"light", "heavy"}
    assert injected["injection_trade_share"].between(0, 1).all()
    assert injected["injection_volume_share"].between(0, 1).all()
    assert (injected["injected_trades"] > 0).all()
    assert injected["episodes"].between(2, 6).all()
    for col in ("injected_trades", "episodes", "injection_trade_share", "injection_volume_share"):
        assert (clean[col] == 0).all()
    assert set(clean["injection_intensity"]) == {"none"}

    assert manifest["n_windows"] == 360
    assert manifest["injected_windows_by_pair"] == (
        windows.groupby("pair")["injected"].sum().astype(int).to_dict()
    )
    assert manifest["injected_windows_by_tier"] == (
        injected["injection_intensity"].value_counts().to_dict()
    )
    assert len(manifest["episodes"]) == 465
    for tier in ("light", "heavy"):
        m = injected["injection_intensity"] == tier
        lo, hi = manifest["realized_trade_share_by_tier"][tier]
        assert injected.loc[m, "injection_trade_share"].min() == pytest.approx(lo, abs=1e-3)
        assert injected.loc[m, "injection_trade_share"].max() == pytest.approx(hi, abs=1e-3)
        vlo, vhi = manifest["realized_volume_share_by_tier"][tier]
        assert injected.loc[m, "injection_volume_share"].min() == pytest.approx(vlo, abs=1e-3)
        assert injected.loc[m, "injection_volume_share"].max() == pytest.approx(vhi, abs=1e-3)


def test_indicator_ranges_are_sane(windows):
    numeric = [
        "n_trades", "n_buy", "quote_volume", "abs_return", "benford_chi2", "benford_mad",
        "round_lot_share", "size_entropy", "duplicate_size_share", "self_match_rate",
        "volume_price_ratio", "ofi_abs", "flow_price_decoupling", "ofi",
    ]
    for col in numeric:
        assert np.isfinite(windows[col].to_numpy(dtype=float)).all(), col
    assert (windows["n_trades"] > 0).all()
    assert ((windows["n_buy"] >= 0) & (windows["n_buy"] <= windows["n_trades"])).all()
    for col in ("round_lot_share", "size_entropy", "duplicate_size_share", "self_match_rate", "ofi_abs"):
        assert windows[col].between(0, 1).all(), col
    assert windows["ofi"].between(-1, 1).all()
    assert (windows["abs_return"] >= 0).all()
    assert (windows["quote_volume"] > 0).all()
    assert (windows["volume_price_ratio"] > 0).all()
    assert (windows["benford_chi2"] >= 0).all() and (windows["benford_mad"] >= 0).all()


def test_clean_windows_match_the_committed_snapshot(windows, snapshot):
    assert len(snapshot) == 929554
    assert set(snapshot["pair"]) == {"SOLUSDT", "ADAUSDT", "LINKUSDT"}
    snap = snapshot.copy()
    snap["window_ms"] = (snap["ts_ms"] // HOUR_MS) * HOUR_MS
    snap["qv"] = snap["price"] * snap["qty"]
    agg = snap.groupby(["pair", "window_ms"]).agg(
        n=("qty", "size"), qv=("qv", "sum"), buys=("taker_buy", "sum")
    )
    clean = windows[windows["injected"] == 0].reset_index(drop=True)
    sample = clean.iloc[[0, 35, 70, 105, 140, 175, 210]]
    for _, row in sample.iterrows():
        ms = int(pd.Timestamp(row["window_start"]).value // 10**6)
        got = agg.loc[(row["pair"], ms)]
        assert int(got["n"]) == int(row["n_trades"])
        assert int(got["buys"]) == int(row["n_buy"])
        assert float(got["qv"]) == pytest.approx(float(row["quote_volume"]), rel=1e-7)


def test_injected_windows_reconstruct_from_snapshot_plus_manifest(windows, snapshot, manifest):
    snap = snapshot.copy()
    snap["window_ms"] = (snap["ts_ms"] // HOUR_MS) * HOUR_MS
    snap["qv"] = snap["price"] * snap["qty"]
    injected = windows[windows["injected"] == 1].reset_index(drop=True)
    by_window = {}
    for ep in manifest["episodes"]:
        by_window.setdefault((ep["pair"], ep["window_start"]), []).append(ep)

    for _, row in injected.head(4).iterrows():
        eps = by_window[(row["pair"], row["window_start"])]
        assert len(eps) == int(row["episodes"])
        assert sum(e["n_trades"] for e in eps) == int(row["injected_trades"])
        inj_qv = sum(e["n_trades"] * e["price"] * e["qty"] for e in eps)
        assert inj_qv == pytest.approx(float(row["injected_quote_volume"]), rel=1e-6)

        ms = int(pd.Timestamp(row["window_start"]).value // 10**6)
        real = snap[(snap["pair"] == row["pair"]) & (snap["window_ms"] == ms)]
        assert len(real) == int(row["n_trades"]) - int(row["injected_trades"])
        assert float(real["qv"].sum()) + inj_qv == pytest.approx(float(row["quote_volume"]), rel=1e-7)

        for e in eps:
            assert ms <= e["start_ms"] <= e["end_ms"] < ms + HOUR_MS
            assert e["n_trades"] == e["buy_trades"] + e["sell_trades"]
            assert abs(e["buy_trades"] - e["sell_trades"]) <= 1
            assert is_round_lot(np.array([e["qty"]]))[0]
            assert e["price"] > 0


def test_train_test_split_is_time_disjoint(windows):
    train = windows[windows["date"] <= "2026-12-22"]
    test = windows[windows["date"] > "2026-12-22"]
    assert len(train) == 216 and len(test) == 144
    assert int(train["injected"].sum()) == 79
    assert int(test["injected"].sum()) == 50
    assert pd.to_datetime(train["window_start"]).max() < pd.to_datetime(test["window_start"]).min()
    assert set(train["date"]).isdisjoint(set(test["date"]))
    assert set(train["pair"]) == set(test["pair"]) == {"SOLUSDT", "ADAUSDT", "LINKUSDT"}


def test_daily_summary_totals(windows):
    daily = pd.read_csv(DATA / "daily_summary.csv")
    assert len(daily) == 15
    assert (daily["windows"] == 24).all()
    assert int(daily["windows"].sum()) == 360
    assert int(daily["injected_windows"].sum()) == 129
    assert int(daily["trades"].sum()) == int(windows["n_trades"].sum())
    assert int(daily["injected_trades"].sum()) == int(windows["injected_trades"].sum())
    assert list(daily.columns)[:3] == ["pair", "date", "windows"]
