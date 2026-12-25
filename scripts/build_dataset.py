#!/usr/bin/env python3
"""Build hourly window indicators from the real snapshot + synthetic wash episodes.

Real source: data/trades_snapshot.csv.gz (Binance Vision aggTrades, 2026-12-20..24).
Injection: each (pair, hour) window is selected independently with probability
0.35. Selected windows receive synthetic wash episodes (balanced buy/sell at a
constant round-lot quantity, 1-4 s spacing, constant price = prevailing real
price so the episode itself cannot move the price):

    light (45% of injected): trade share 3-8%,  volume share 5-12%,  2-4 episodes
    heavy (55% of injected): trade share 10-25%, volume share 10-30%, 3-6 episodes

Per episode the round-lot quantity is chosen on nearest_round_lot(target
notional / prevailing price); buy/sell sides alternate. All parameters and
every episode's start/end time are written to data/injection_manifest.json.
The labels are window-level (`injected`), so a window is positive if any
episode falls in it.

Outputs:
    data/window_indicators.csv   one row per (pair, hour) with indicators + labels
    data/daily_summary.csv       per (pair, day) means
    data/injection_manifest.json config + exact episode times

    python3 scripts/build_dataset.py
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.indicators import nearest_round_lot, window_indicators  # noqa: E402

DATA = ROOT / "data"
SNAP = DATA / "trades_snapshot.csv.gz"
OUT = DATA / "window_indicators.csv"
DAILY = DATA / "daily_summary.csv"
MANIFEST = DATA / "injection_manifest.json"

SEED = 25
INJECT_PROB = 0.35
LIGHT_PROB = 0.45
TIERS = {
    "light": {"trade_share": (0.03, 0.08), "volume_share": (0.05, 0.12), "episodes": (2, 4)},
    "heavy": {"trade_share": (0.10, 0.25), "volume_share": (0.10, 0.30), "episodes": (3, 6)},
}
HOUR_MS = 3_600_000


def _iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def inject_wash(
    real: pd.DataFrame,
    hour_start_ms: int,
    rng: np.random.Generator,
    tier: str,
) -> tuple[pd.DataFrame, dict, list[dict]]:
    """Create synthetic wash trades within one hour window.

    Returns (injected trades DataFrame, window-level info, episode records).
    """
    params = TIERS[tier]
    real = real.sort_values("ts_ms", kind="mergesort")
    n_real = len(real)
    real_ts = real["ts_ms"].to_numpy(dtype=np.int64)
    real_px = real["price"].to_numpy(dtype=float)
    real_qv = float((real["price"] * real["qty"]).sum())

    n_inj = int(round(rng.uniform(*params["trade_share"]) * n_real))
    n_inj = int(np.clip(n_inj, 10, 700))
    n_episodes = int(rng.integers(params["episodes"][0], params["episodes"][1] + 1))
    target_qv = rng.uniform(*params["volume_share"]) * real_qv
    avg_notional = target_qv / n_inj

    base_counts = [n_inj // n_episodes] * n_episodes
    for i in range(n_inj % n_episodes):
        base_counts[i] += 1

    rows = []
    episodes = []
    for k, cnt in enumerate(base_counts):
        if cnt < 2:
            continue
        spacing_ms = float(rng.uniform(1.0, 4.0) * 1000.0)
        latest_start = 3_600_000 - 30_000 - spacing_ms * cnt
        start_rel = float(rng.uniform(60_000.0, max(61_000.0, min(3_540_000.0, latest_start))))
        start_ms = hour_start_ms + int(start_rel)
        times = (start_ms + np.arange(cnt, dtype=np.int64) * int(spacing_ms))
        # keep inside the hour
        times = np.clip(times, hour_start_ms + 60_000, hour_start_ms + 3_590_000)

        pos = int(np.searchsorted(real_ts, start_ms, side="right") - 1)
        price_ref = float(real_px[pos]) if pos >= 0 else float(real_px[0])
        qty = nearest_round_lot(avg_notional * rng.uniform(0.8, 1.2) / price_ref)

        # balanced alternating sides
        n_buy = cnt // 2
        sides = np.array([1, 0] * (cnt // 2) + ([int(rng.integers(0, 2))] if cnt % 2 else []), dtype=int)
        if cnt % 2:
            # make an odd count as balanced as possible (difference of one)
            sides = np.array([1, 0] * n_buy + [1 if rng.random() < 0.5 else 0], dtype=int)
        rng.shuffle(sides)
        for t, s in zip(times, sides):
            rows.append({"ts_ms": int(t), "price": price_ref, "qty": qty, "taker_buy": int(s)})
        episodes.append(
            {
                "episode": k + 1,
                "start_ms": int(times[0]),
                "end_ms": int(times[-1]),
                "n_trades": int(cnt),
                "qty": qty,
                "price": price_ref,
                "buy_trades": int(np.sum(sides == 1)),
                "sell_trades": int(np.sum(sides == 0)),
            }
        )

    inj = pd.DataFrame(rows, columns=["ts_ms", "price", "qty", "taker_buy"])
    inj_qv = float((inj["price"] * inj["qty"]).sum()) if len(inj) else 0.0
    info = {
        "injected": 1,
        "injection_intensity": tier,
        "episodes": len(episodes),
        "injected_trades": int(len(inj)),
        "injected_quote_volume": inj_qv,
        "injection_trade_share": round(len(inj) / n_real, 5),
        "injection_volume_share": round(inj_qv / real_qv, 5) if real_qv > 0 else 0.0,
    }
    return inj, info, episodes


def main() -> int:
    trades = pd.read_csv(SNAP)
    trades["window_ms"] = (trades["ts_ms"] // HOUR_MS) * HOUR_MS
    rng = np.random.default_rng(SEED)

    rows = []
    episode_manifest = []
    pairs = sorted(trades["pair"].unique())
    for pair in pairs:
        pair_df = trades[trades["pair"] == pair]
        hours = sorted(pair_df["window_ms"].unique())
        for hour_ms in hours:
            real = pair_df[pair_df["window_ms"] == hour_ms][["ts_ms", "price", "qty", "taker_buy"]]
            injected = rng.random() < INJECT_PROB
            if injected:
                tier = "light" if rng.random() < LIGHT_PROB else "heavy"
                inj, info, episodes = inject_wash(real, int(hour_ms), rng, tier)
                combined = pd.concat([real, inj], ignore_index=True)
                for ep in episodes:
                    episode_manifest.append(
                        {"pair": pair, "window_start": _iso(int(hour_ms)), **ep}
                    )
            else:
                combined = real
                info = {
                    "injected": 0,
                    "injection_intensity": "none",
                    "episodes": 0,
                    "injected_trades": 0,
                    "injected_quote_volume": 0.0,
                    "injection_trade_share": 0.0,
                    "injection_volume_share": 0.0,
                }
            ind = window_indicators(combined)
            rows.append(
                {
                    "pair": pair,
                    "window_start": _iso(int(hour_ms)),
                    "date": _iso(int(hour_ms))[:10],
                    **ind,
                    **info,
                }
            )

    windows = pd.DataFrame(rows).sort_values(["window_start", "pair"]).reset_index(drop=True)
    windows.to_csv(OUT, index=False, float_format="%.8g")

    daily = (
        windows.groupby(["pair", "date"], sort=True)
        .agg(
            windows=("injected", "size"),
            injected_windows=("injected", "sum"),
            trades=("n_trades", "sum"),
            injected_trades=("injected_trades", "sum"),
            quote_volume=("quote_volume", "sum"),
            benford_chi2=("benford_chi2", "mean"),
            benford_mad=("benford_mad", "mean"),
            round_lot_share=("round_lot_share", "mean"),
            size_entropy=("size_entropy", "mean"),
            duplicate_size_share=("duplicate_size_share", "mean"),
            self_match_rate=("self_match_rate", "mean"),
            volume_price_ratio=("volume_price_ratio", "mean"),
            ofi_abs=("ofi_abs", "mean"),
            flow_price_decoupling=("flow_price_decoupling", "mean"),
        )
        .reset_index()
    )
    daily.to_csv(DAILY, index=False, float_format="%.8g")

    manifest = {
        "seed": SEED,
        "source_snapshot": "data/trades_snapshot.csv.gz",
        "window": "UTC hour",
        "inject_probability": INJECT_PROB,
        "light_probability_given_injected": LIGHT_PROB,
        "tiers": {k: {kk: list(vv) for kk, vv in v.items()} for k, v in TIERS.items()},
        "episode_design": (
            "constant price = prevailing real trade price at episode start; constant "
            "round-lot qty per episode; alternating/balanced buy and sell taker sides; "
            "1-4 s spacing; episodes designed not to move price"
        ),
        "n_windows": int(len(windows)),
        "windows_by_pair": windows.groupby("pair")["injected"].size().astype(int).to_dict(),
        "injected_windows_by_pair": windows.groupby("pair")["injected"].sum().astype(int).to_dict(),
        "injected_windows_by_tier": windows.loc[windows["injected"] == 1, "injection_intensity"]
        .value_counts().to_dict(),
        "realized_trade_share_by_tier": {
            tier: [
                round(float(windows.loc[windows["injection_intensity"] == tier, "injection_trade_share"].min()), 4),
                round(float(windows.loc[windows["injection_intensity"] == tier, "injection_trade_share"].max()), 4),
            ]
            for tier in ("light", "heavy")
        },
        "realized_volume_share_by_tier": {
            tier: [
                round(float(windows.loc[windows["injection_intensity"] == tier, "injection_volume_share"].min()), 4),
                round(float(windows.loc[windows["injection_intensity"] == tier, "injection_volume_share"].max()), 4),
            ]
            for tier in ("light", "heavy")
        },
        "episodes": episode_manifest,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"windows {len(windows)}; injected {int(windows['injected'].sum())} "
          f"({windows['injected'].mean():.3f})")
    print("by pair/injected:", windows.groupby("pair")["injected"].agg(["size", "sum"]).to_dict("index"))
    print("tiers:", manifest["injected_windows_by_tier"], "episodes:", len(episode_manifest))
    for col in [
        "benford_chi2", "benford_mad", "round_lot_share", "size_entropy",
        "duplicate_size_share", "self_match_rate", "volume_price_ratio",
        "ofi_abs", "flow_price_decoupling",
    ]:
        a = windows.loc[windows["injected"] == 0, col].median()
        b = windows.loc[windows["injected"] == 1, col].median()
        print(f"  {col:22s} median clean {a:12.4f}  injected {b:12.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
