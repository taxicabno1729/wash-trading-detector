#!/usr/bin/env python3
"""Evaluate single indicators and a logistic composite on hourly windows.

Split: time-based. Train = 2026-12-20..22 (3 days), test = 2026-12-23..24 (2 days).
Indicators are compared by ROC-AUC on test, oriented by the direction seen on
train. The composite (logistic regression on 9 transformed indicators) is
fitted on train only; thresholds are chosen on train only (F1-optimal and a
train-clean 5%-FPR cut) and then applied unchanged to test.

Outputs: results.json, figures/indicator_auc.svg

    python3 -m src.run_analysis
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.metrics import (
    best_f1_threshold,
    fpr_threshold,
    roc_auc,
    summary_at,
)
from src.model import (
    INDICATOR_COLUMNS,
    MODEL_FEATURES,
    TRANSFORM_DESCRIPTION,
    add_relative_volume,
    fit_composite,
    fit_volume_medians,
    score,
)
from src.svg_chart import render_auc_chart_svg

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
WINDOWS = DATA / "window_indicators.csv"
MANIFEST = DATA / "injection_manifest.json"
OUT = ROOT / "results.json"
FIG = ROOT / "figures" / "indicator_auc.svg"

SEED = 25
TRAIN_END_DATE = "2026-12-22"
TARGET_FPR = 0.05

DESCRIPTIONS = {
    "benford_chi2": "First-digit Benford chi-square on trade quantities (higher = worse Benford fit)",
    "benford_mad": "First-digit Benford mean absolute deviation (higher = worse fit)",
    "round_lot_share": "Share of quantities equal to m*10^k with m in {1, 2, 2.5, 5}",
    "size_entropy": "Normalized Shannon entropy of trade sizes (0..1)",
    "duplicate_size_share": "Share of trades in size values occurring at least 5 times in the hour",
    "self_match_rate": "Adjacent opposite-side same-size trades within 2 s, per adjacent pair",
    "volume_price_ratio": "Hourly quote volume / (|log return| + 0.002); pair-normalized by train median in the model",
    "ofi_abs": "|taker-buy quote volume - taker-sell quote volume| / total quote volume",
    "flow_price_decoupling": "(1 - |ofi|) * (1 - min(1, |return| / 0.01)): balanced flow with a flat price",
}


def main() -> int:
    windows = pd.read_csv(WINDOWS)
    manifest = json.loads(MANIFEST.read_text())

    train = windows[windows["date"] <= TRAIN_END_DATE].copy().reset_index(drop=True)
    test = windows[windows["date"] > TRAIN_END_DATE].copy().reset_index(drop=True)
    y_tr = train["injected"].to_numpy(dtype=int)
    y_te = test["injected"].to_numpy(dtype=int)

    medians = fit_volume_medians(train)
    train = add_relative_volume(train, medians)
    test = add_relative_volume(test, medians)

    # ---------------- single-indicator AUCs ----------------
    indicators = {}
    for col in INDICATOR_COLUMNS:
        tr_auc = roc_auc(y_tr, train[col].to_numpy(dtype=float))
        te_auc = roc_auc(y_te, test[col].to_numpy(dtype=float))
        direction = "higher_in_wash" if tr_auc >= 0.5 else "lower_in_wash"
        oriented = te_auc if direction == "higher_in_wash" else 1.0 - te_auc
        indicators[col] = {
            "description": DESCRIPTIONS[col],
            "train_auc": round(tr_auc, 4),
            "test_auc": round(te_auc, 4),
            "direction_from_train": direction,
            "test_auc_oriented": round(oriented, 4),
            "train_median_clean": round(float(train.loc[y_tr == 0, col].median()), 6),
            "train_median_injected": round(float(train.loc[y_tr == 1, col].median()), 6),
            "test_median_clean": round(float(test.loc[y_te == 0, col].median()), 6),
            "test_median_injected": round(float(test.loc[y_te == 1, col].median()), 6),
        }
    best_single_name = max(
        indicators, key=lambda c: max(indicators[c]["train_auc"], 1.0 - indicators[c]["train_auc"])
    )
    best_single = {
        "name": best_single_name,
        "selection": "max oriented train AUC among single indicators",
        "train_auc_oriented": round(
            max(indicators[best_single_name]["train_auc"], 1.0 - indicators[best_single_name]["train_auc"]), 4
        ),
        "test_auc_oriented": indicators[best_single_name]["test_auc_oriented"],
    }

    # ---------------- logistic composite (train-fitted) ----------------
    bundle = fit_composite(train, y_tr, seed=SEED)
    s_tr = score(bundle, train)
    s_te = score(bundle, test)
    t_f1 = best_f1_threshold(y_tr, s_tr)
    t_fpr5 = fpr_threshold(y_tr, s_tr, TARGET_FPR)
    t_fpr1 = fpr_threshold(y_tr, s_tr, 0.01)
    thresholds = {"f1_train": t_f1, "train_fpr5": t_fpr5, "train_fpr1": t_fpr1}

    comp = {
        "type": "logistic_regression (sklearn, C=1.0, standardized transformed features)",
        "features": MODEL_FEATURES,
        "feature_transforms": TRANSFORM_DESCRIPTION,
        "pair_volume_medians_train": {k: round(v, 4) for k, v in medians.items()},
        "coefficients": bundle["coefficients"],
        "intercept": bundle["intercept"],
        "threshold_rules": {
            "f1_train": "F1-optimal on train windows (2026-12-20..22)",
            "train_fpr5": "95th percentile of train clean-window scores (5% FPR target)",
            "train_fpr1": "99th percentile of train clean-window scores (1% FPR target)",
        },
        "train": summary_at(y_tr, s_tr, thresholds),
        "test": summary_at(y_te, s_te, thresholds),
    }

    primary_t = t_f1
    pred_tr = s_tr >= primary_t
    pred_te = s_te >= primary_t

    def _block(mask: np.ndarray) -> dict:
        n = int(mask.sum())
        flagged = int(pred_te[mask].sum())
        return {"n": n, "flagged": flagged, "rate": round(flagged / n, 4) if n else 0.0}

    by_intensity = {}
    for tier in ("light", "heavy"):
        m = (test["injected"].to_numpy() == 1) & (test["injection_intensity"].to_numpy() == tier)
        by_intensity[tier] = _block(m)
        by_intensity[tier]["label"] = "recall"
    clean_m = test["injected"].to_numpy() == 0
    by_intensity["clean"] = _block(clean_m)
    by_intensity["clean"]["label"] = "false_positive_rate"

    by_pair = {}
    for pair in sorted(windows["pair"].unique()):
        m = test["pair"].to_numpy() == pair
        pos = m & (test["injected"].to_numpy() == 1)
        neg = m & (test["injected"].to_numpy() == 0)
        by_pair[pair] = {
            "windows": int(m.sum()),
            "injected": int(pos.sum()),
            "recall": round(float(pred_te[pos].mean()), 4) if pos.any() else None,
            "fpr": round(float(pred_te[neg].mean()), 4) if neg.any() else None,
        }

    fn_df = test[(test["injected"] == 1) & (~pred_te)].sort_values("window_start")
    fp_df = test[(test["injected"] == 0) & pred_te].sort_values("window_start")
    false_negatives = [
        {
            "pair": r.pair,
            "window_start": r.window_start,
            "injection_intensity": r.injection_intensity,
            "score": round(float(s_te[i]), 4),
            "injection_trade_share": round(float(r.injection_trade_share), 4),
            "injection_volume_share": round(float(r.injection_volume_share), 4),
        }
        for i, r in fn_df.iterrows()
    ]
    false_positives = [
        {
            "pair": r.pair,
            "window_start": r.window_start,
            "score": round(float(s_te[i]), 4),
            "round_lot_share": round(float(r.round_lot_share), 4),
            "self_match_rate": round(float(r.self_match_rate), 4),
            "benford_chi2": round(float(r.benford_chi2), 2),
            "volume_price_ratio_rel": round(float(r.volume_price_ratio_rel), 2),
        }
        for i, r in fp_df.iterrows()
    ]

    # ---------------- chart ----------------
    items = [
        {
            "label": "Composite (logistic)", "auc": comp["test"]["roc_auc"],
            "highlight": True, "note": "test ROC-AUC",
        }
    ]
    for col in sorted(INDICATOR_COLUMNS, key=lambda c: -indicators[c]["test_auc_oriented"]):
        items.append(
            {
                "label": col.replace("_", " "),
                "auc": indicators[col]["test_auc_oriented"],
                "highlight": False,
                "note": indicators[col]["direction_from_train"].replace("_in_wash", ""),
            }
        )
    chart = render_auc_chart_svg(
        items,
        title="Wash-window detection: held-out AUC (test = 2026-12-23..24)",
        subtitle=(
            "Real Binance Vision trades + synthetic wash episodes (window label). "
            "Indicators oriented by the train-split direction; composite is train-fitted."
        ),
        out_path=FIG,
    )
    chart["path"] = str(FIG.relative_to(ROOT))

    total_real = int((windows["n_trades"] - windows["injected_trades"]).sum())
    results = {
        "config": {
            "seed": SEED,
            "source": "Binance Vision spot daily aggTrades (public, keyless)",
            "snapshot": "data/trades_snapshot.csv.gz",
            "injection_manifest": "data/injection_manifest.json",
            "seed_injection": manifest["seed"],
            "split": "time-based: train dates <= 2026-12-22, test dates 2026-12-23..24",
            "train_end_date": TRAIN_END_DATE,
            "target_fpr_for_secondary_threshold": TARGET_FPR,
            "indicator_orientation": "test AUC oriented by the direction (higher/lower in wash) observed on train",
            "composite": "logistic regression on fixed transforms fitted on train; thresholds chosen on train only",
        },
        "dataset": {
            "pairs": sorted(windows["pair"].unique().tolist()),
            "windows": int(len(windows)),
            "windows_per_pair": windows.groupby("pair").size().astype(int).to_dict(),
            "date_range": [str(windows["date"].min()), str(windows["date"].max())],
            "real_trades": total_real,
            "injected_trades": int(windows["injected_trades"].sum()),
            "windows_injected": int(windows["injected"].sum()),
            "injected_rate": round(float(windows["injected"].mean()), 4),
            "tiers": manifest["injected_windows_by_tier"],
            "episodes": len(manifest["episodes"]),
            "injection_probability": manifest["inject_probability"],
            "light_probability_given_injected": manifest["light_probability_given_injected"],
            "tier_params": manifest["tiers"],
            "realized_trade_share_by_tier": manifest.get("realized_trade_share_by_tier"),
            "realized_volume_share_by_tier": manifest.get("realized_volume_share_by_tier"),
            "episode_design": manifest["episode_design"],
        },
        "split": {
            "train": {
                "dates": [str(train["date"].min()), str(train["date"].max())],
                "windows": int(len(train)),
                "injected": int(y_tr.sum()),
                "injected_rate": round(float(y_tr.mean()), 4),
            },
            "test": {
                "dates": [str(test["date"].min()), str(test["date"].max())],
                "windows": int(len(test)),
                "injected": int(y_te.sum()),
                "injected_rate": round(float(y_te.mean()), 4),
            },
        },
        "indicators": indicators,
        "indicator_order": INDICATOR_COLUMNS,
        "best_single_indicator": best_single,
        "composite": comp,
        "test_by_intensity_at_f1": by_intensity,
        "test_by_pair_at_f1": by_pair,
        "error_analysis": {
            "primary_threshold": round(float(primary_t), 6),
            "train_false_positives": int((pred_tr & (y_tr == 0)).sum()),
            "test_false_negatives": len(false_negatives),
            "test_false_positives": len(false_positives),
            "false_negatives": false_negatives,
            "false_positives": false_positives,
        },
        "chart": chart,
        "caveats": [
            "Labels describe synthetic wash episodes injected into real trades, not proven market manipulation.",
            "Injected episodes use round-lot quantities, balanced alternating sides, 1-4 s spacing and a constant price by design; real wash trading may differ, so AUCs are optimistic and indicator rankings are specific to this injection model.",
            "Two intensity tiers exist (light 45%, heavy 55% of injected windows); recall is reported by tier because light episodes are much harder.",
            "Benford's law assumes naturally occurring unconstrained numbers; exchange lot sizes, tick sizes and prices constrain trade quantities, so clean windows already deviate strongly from Benford (chi-square baseline is large).",
            "volume_price_ratio has a 20 bps return floor in the denominator and is noisy when the hourly return is near zero; it is pair-normalized using train medians only.",
            "Held-out test is small: 144 windows (3 pairs x 2 days) with ~52 injected; AUC and F1 have wide uncertainty and a single seed is used.",
            "Windows are hourly and pair-level; wash episodes spanning hours or coordinated across pairs are outside this scope.",
        ],
    }
    OUT.write_text(json.dumps(results, indent=2) + "\n")

    print(f"wrote {OUT} and {FIG.relative_to(ROOT)}")
    print(f"windows train {len(train)} (inj {int(y_tr.sum())}), test {len(test)} (inj {int(y_te.sum())})")
    print("single indicators (train AUC -> test AUC, oriented):")
    for col in INDICATOR_COLUMNS:
        d = indicators[col]
        print(
            f"  {col:22s} train {d['train_auc']:.3f}  test {d['test_auc']:.3f}  "
            f"oriented {d['test_auc_oriented']:.3f}  ({d['direction_from_train']})"
        )
    print(f"best single by train: {best_single_name} (test oriented {best_single['test_auc_oriented']:.3f})")
    ct = comp["test"]
    print(f"composite test ROC-AUC {ct['roc_auc']:.4f} PR-AUC {ct['pr_auc']:.4f}")
    print(f"  at f1_train={t_f1:.4f}: P {ct['f1_train']['precision']:.3f} R {ct['f1_train']['recall']:.3f} "
          f"F1 {ct['f1_train']['f1']:.3f} FPR {ct['f1_train']['fpr']:.3f} alerts {ct['f1_train']['alerts']}")
    print(f"  at train_fpr5={t_fpr5:.4f}: P {ct['train_fpr5']['precision']:.3f} R {ct['train_fpr5']['recall']:.3f} "
          f"FPR {ct['train_fpr5']['fpr']:.3f}")
    print(f"  at train_fpr1={t_fpr1:.4f}: P {ct['train_fpr1']['precision']:.3f} R {ct['train_fpr1']['recall']:.3f} "
          f"FPR {ct['train_fpr1']['fpr']:.3f}")
    print("by intensity at f1:", by_intensity)
    print("by pair at f1:", by_pair)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
