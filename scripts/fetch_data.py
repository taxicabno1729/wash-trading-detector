#!/usr/bin/env python3
"""Fetch Binance Vision daily aggTrades and write a normalized trade snapshot.

Source (public, no API key):
    https://data.binance.vision/data/spot/daily/aggTrades/<PAIR>/<PAIR>-aggTrades-<YYYY-MM-DD>.zip

Five days (2026-12-20 .. 2026-12-24) for SOLUSDT, ADAUSDT and LINKUSDT.
Each source row is normalized to:
    pair, ts_ms, price, qty, taker_buy
    - ts_ms: transaction time (microseconds in source) // 1000
    - taker_buy: 1 when is_buyer_maker is False (aggressor bought), else 0
Aggregate trade ids are dropped; the full source zips are cached under
data/_cache/ (gitignored) and their SHA256s are recorded in the manifest.

Outputs:
    data/trades_snapshot.csv.gz   (deterministic gzip, mtime=0)
    data/source_manifest.json     (URLs, per-file rows, zip SHA256, snapshot SHA256)

    python3 scripts/fetch_data.py
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import urllib.request
import zipfile
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CACHE = DATA / "_cache"
SNAPSHOT = DATA / "trades_snapshot.csv.gz"
MANIFEST = DATA / "source_manifest.json"

PAIRS = ["SOLUSDT", "ADAUSDT", "LINKUSDT"]
START = date(2026, 12, 20)
END = date(2026, 12, 24)  # inclusive

BASE_URL = "https://data.binance.vision/data/spot/daily/aggTrades/{pair}/{pair}-aggTrades-{day}.zip"
COLUMNS = [
    "agg_trade_id", "price", "qty", "first_trade_id", "last_trade_id",
    "transact_time", "is_buyer_maker", "is_best_match",
]


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _fetch_zip(pair: str, day: date) -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    dest = CACHE / f"{pair}-aggTrades-{day.isoformat()}.zip"
    if not dest.exists():
        url = BASE_URL.format(pair=pair, day=day.isoformat())
        with urllib.request.urlopen(url, timeout=120) as resp:
            dest.write_bytes(resp.read())
    return dest


def _normalize(zip_path: Path, pair: str) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if n.endswith(".csv")]
        if len(names) != 1:
            raise ValueError(f"expected one CSV in {zip_path}, got {names}")
        raw = zf.read(names[0])
    df = pd.read_csv(
        io.BytesIO(raw), header=None, names=COLUMNS,
        dtype={"price": "float64", "qty": "float64", "transact_time": "int64",
               "is_buyer_maker": "str"},
    )
    if len(df) == 0:
        raise ValueError(f"empty source file {zip_path}")
    maker = df["is_buyer_maker"].str.lower().eq("true")
    out = pd.DataFrame(
        {
            "pair": pair,
            "ts_ms": (df["transact_time"] // 1000).astype("int64"),
            "price": df["price"].astype("float64"),
            "qty": df["qty"].astype("float64"),
            "taker_buy": (~maker).astype("int8"),
        }
    )
    return out.sort_values("ts_ms", kind="mergesort").reset_index(drop=True)


def main() -> int:
    frames = []
    manifest_files = []
    day = START
    while day <= END:
        for pair in PAIRS:
            zip_path = _fetch_zip(pair, day)
            zbytes = zip_path.read_bytes()
            df = _normalize(zip_path, pair)
            frames.append(df)
            manifest_files.append(
                {
                    "pair": pair,
                    "date": day.isoformat(),
                    "url": BASE_URL.format(pair=pair, day=day.isoformat()),
                    "rows": int(len(df)),
                    "zip_bytes": len(zbytes),
                    "zip_sha256": _sha256_bytes(zbytes),
                }
            )
        day += timedelta(days=1)

    snapshot = pd.concat(frames, ignore_index=True)
    # deterministic gzip (mtime=0) so reruns hash identically
    DATA.mkdir(exist_ok=True)
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0, compresslevel=9) as gz:
        snapshot.to_csv(io.TextIOWrapper(gz, encoding="utf-8"), index=False)
    raw_bytes = buf.getvalue()
    SNAPSHOT.write_bytes(raw_bytes)

    manifest = {
        "source": "Binance Vision spot daily aggTrades (public, keyless)",
        "url_template": BASE_URL,
        "pairs": PAIRS,
        "dates": [d.isoformat() for d in ([START + timedelta(days=i) for i in range((END - START).days + 1)])],
        "normalization": {
            "ts_ms": "transact_time // 1000",
            "taker_buy": "1 if is_buyer_maker == False else 0",
            "dropped": ["agg_trade_id", "first_trade_id", "last_trade_id", "is_best_match"],
            "note": "price and qty are the exchange-reported trade price and base quantity",
        },
        "files": manifest_files,
        "snapshot": {
            "path": "data/trades_snapshot.csv.gz",
            "rows": int(len(snapshot)),
            "sha256": _sha256_bytes(raw_bytes),
            "gzip_bytes": len(raw_bytes),
        },
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"snapshot: {len(snapshot)} trades, {len(raw_bytes)/1e6:.2f} MB gzip")
    qv = (snapshot["price"] * snapshot["qty"]).groupby(snapshot["pair"]).sum()
    for pair in PAIRS:
        sub = snapshot[snapshot["pair"] == pair]
        print(
            f"  {pair}: {len(sub)} trades, notional ${qv[pair]:,.0f}, "
            f"{pd.to_datetime(sub['ts_ms'].min(), unit='ms')} -> "
            f"{pd.to_datetime(sub['ts_ms'].max(), unit='ms')}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
