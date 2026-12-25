# wash-trading-detector

Hourly market-integrity indicators for crypto wash-trading detection on **real
Binance spot trades**, with synthetic wash episodes injected into the real tape
at known times and a train-fitted detector evaluated on a later, held-out period.

**Real data, synthetic labels.** The tape is 929,554 real aggTrades from
Binance Vision (SOLUSDT, ADAUSDT, LINKUSDT; 2026-12-20..24). The positive-class
labels are 129 hours where synthetic wash episodes were injected — they are
*not* evidence that real wash trading occurred in those hours, and AUCs are
optimistic with respect to real manipulation.

![Indicator AUCs](figures/indicator_auc.svg)

## Data and provenance

- Source: public, keyless Binance Vision daily aggTrades zips,
  `https://data.binance.vision/data/spot/daily/aggTrades/<PAIR>/<PAIR>-aggTrades-<YYYY-MM-DD>.zip`
  for SOLUSDT, ADAUSDT, LINKUSDT × 2026-12-20..24 (15 files).
- Committed snapshot `data/trades_snapshot.csv.gz` (6.5 MB gzip): 929,554 real
  trades, normalized to `pair, ts_ms, price, qty, taker_buy`
  (`taker_buy = 1` when `is_buyer_maker` is False). Notional over the 5 days:
  SOL $912.4M, ADA $69.5M, LINK $44.8M.
- `data/source_manifest.json` records every source URL, row count, zip bytes
  and SHA256, the snapshot SHA256, and the normalization.
- `scripts/fetch_data.py` re-downloads and rebuilds the snapshot (zips cached in
  gitignored `data/_cache/`). CI never fetches: it runs on the committed files.
- `scripts/build_dataset.py` (seed 25) builds the 360 hourly windows and injects
  the synthetic episodes; `data/injection_manifest.json` lists every episode's
  exact start/end (ms), count, round-lot quantity, constant price and buy/sell
  split.

## Hourly windows and injection

360 windows = 3 pairs × 5 days × 24 hours. Every window has 246–23,147 trades.
129 windows (35.8%) are injected with 465 episodes totalling 33,026 synthetic
trades. Injection probability is 0.35 per window, independent across windows;
two intensity tiers:

| Tier | Windows | Target trade share | Target volume share | Episodes | Realized trade share | Realized volume share |
|---|---|---|---|---|---|---|
| light (45% of injected) | 59 | 3–8% | 5–12% | 2–4 | 3.3–7.8% | 4.3–14.5% |
| heavy (55% of injected) | 70 | 10–25% | 10–30% | 3–6 | 10.3–24.2% | 8.9–36.1% |

Realized volume shares overshoot the targets because the round-lot quantity is
chosen on a discrete ladder (`nearest_round_lot(target notional / price)`).
Each episode: constant round-lot quantity, balanced alternating taker sides
(difference ≤ 1 trade), 1–4 s spacing, starting 60 s–3,540 s into the hour, and
a constant price equal to the prevailing real trade price at episode start —
by design the episode itself cannot move the price. Real trades inside the same
hour still move the price; nothing else is altered. This is a strong, stylized
injection: real wash traders may randomize sizes, sides and timing.

## Indicators (per window)

| Indicator | Definition |
|---|---|
| `benford_chi2`, `benford_mad` | first-significant-digit Benford chi-square and mean absolute deviation on trade quantities |
| `round_lot_share` | share of quantities equal to `m·10^k`, `m ∈ {1, 2, 2.5, 5}` |
| `size_entropy` | Shannon entropy of trade sizes / log(n), in [0,1] |
| `duplicate_size_share` | share of trades whose size value occurs ≥ 5 times in the hour |
| `self_match_rate` | adjacent opposite-side, same-size trades within 2 s, per adjacent pair |
| `volume_price_ratio` | hourly quote volume / (`|log(close/open)|` + 0.002) |
| `ofi_abs` | `|buy quote − sell quote| / total quote` (taker side) |
| `flow_price_decoupling` | `(1 − |ofi|) · (1 − min(1, |return| / 0.01))` |

For the composite, each pair's `volume_price_ratio` is divided by its **training**
median, then fixed monotone transforms are applied (`log1p` for Benford chi²,
MAD×100, round-lot share×100, duplicate share×100, self-match×1000, relative
volume; `size_entropy`, `ofi_abs` and `flow_price_decoupling` as-is),
standardized on train, and fed to logistic regression (C=1, seed 25).
Transforms and coefficients are in `results.json`.

## Split, thresholds, and what was evaluated

- **Time split:** train = 2026-12-20..22 (216 windows, 79 injected, 36.6%);
  test = 2026-12-23..24 (144 windows, 50 injected, 34.7%). No window is in both.
- **Thresholds chosen on train only:** F1-optimal (`0.4033`), a 5%-train-FPR cut
  (`0.5044`, 95th percentile of train clean scores) and a 1%-train-FPR cut
  (`0.9219`, 99th percentile). Applied unchanged to test.
- Single indicators are oriented by the direction observed on train; test AUC is
  then reported.

## Single-indicator results (ROC-AUC)

| Indicator | Train AUC | Test AUC | Test AUC (oriented) | Direction from train |
|---|---|---|---|---|
| benford_chi2 | 0.564 | 0.558 | 0.558 | higher in wash |
| benford_mad | 0.603 | 0.633 | 0.633 | higher in wash |
| round_lot_share | 0.962 | 0.844 | 0.844 | higher in wash |
| size_entropy | 0.340 | 0.321 | 0.679 | lower in wash |
| duplicate_size_share | 0.612 | 0.622 | 0.622 | higher in wash |
| self_match_rate | 0.792 | 0.861 | 0.861 | higher in wash |
| volume_price_ratio | 0.516 | 0.465 | 0.465 | higher in wash |
| ofi_abs | 0.481 | 0.498 | 0.502 | lower in wash |
| flow_price_decoupling | 0.436 | 0.405 | 0.595 | lower in wash |

Train-selected best single indicator: `round_lot_share` (train oriented AUC
0.962, test 0.844). The best single indicator on test is `self_match_rate`
(0.861). No indicator dominates both splits.

## Composite and operating points

Logistic composite: **test ROC-AUC 0.8966, PR-AUC 0.7694** (train ROC-AUC
0.9808 — a sizeable generalization gap), beating every single indicator on test.

| Threshold (chosen on train) | Test precision | Test recall | Test F1 | Test FPR | Alerts |
|---|---|---|---|---|---|
| F1-optimal 0.4033 | 0.700 | 0.980 | 0.8167 | 0.2234 | 70 / 144 |
| 5%-train-FPR 0.5044 | 0.700 | 0.980 | 0.8167 | 0.2234 | 70 / 144 |
| 1%-train-FPR 0.9219 | 0.750 | 0.600 | 0.6667 | 0.1064 | 40 / 144 |

At the F1 threshold: 49/50 injected windows caught, 21/94 clean windows flagged.
By injection intensity: light recall 0.9545 (21/22), heavy recall 1.000
(28/28); the single false negative is a light ADAUSDT window
(2026-12-24 03:00 UTC, trade share 5.1%, volume share 6.3%, score 0.141).
By pair: ADA recall 0.95 / FPR 0.250; LINK 1.00 / 0.000; SOL 1.00 / 0.424.
Per-window false positives/negatives are listed in `results.json`.

## What actually worked — and what did not

1. **Round lots and rapid opposite-side same-size pairs carry the signal.**
   `self_match_rate` (test 0.861) and `round_lot_share` (0.844) are the strongest
   single features; entropy (0.679) and duplicate size share (0.622) add support.
   This matches the injection mechanism (repeated round-lot, alternating sides)
   and would be the first thing to check on real tapes.
2. **Benford is weak here.** Chi-square reaches only 0.558 test AUC (MAD 0.633).
   Clean windows already have median chi-square 225 (train) / 264 (test) versus
   an expectation of 8 under a true Benford process: exchange trade quantities
   are constrained by lot sizes and prices, so Benford's law is a poor baseline
   for crypto trade sizes. Benford alone would not be a usable detector.
3. **Volume-vs-price-move failed, contrary to the usual intuition.** Its test AUC
   is 0.465 — worse than chance — and `ofi_abs` is 0.502. Even with 10–30% extra
   volume and balanced flow at a constant price, the hourly
   `volume / (|return| + 0.002)` ratio did not reliably increase: real hourly
   returns and volumes are noisy and the 20 bps denominator floor dominates the
   quiet hours. `flow_price_decoupling` is modest (0.595). Volume without price
   movement was **not** the strongest signal in this dataset.
4. **The composite is better than any single indicator but not immune to drift.**
   Test ROC-AUC 0.897 (PR-AUC 0.769) vs 0.861 for the best single indicator on
   test. Train ROC-AUC is 0.981, so ~0.08 AUC is lost out of time. The
   5%-train-FPR threshold flags 22.3% of held-out clean windows (SOL 42.4%,
   ADA 25.0%, LINK 0.0%); held-out clean windows score high on the same
   features (test clean medians: relative volume 1.38 vs 0.98 train, size
   entropy 0.83 vs 0.85 train, Benford chi-square 264 vs 225 train). A stricter
   1%-train-FPR cut brings test FPR down to 10.6% but recall falls to 60%.
   Thresholds must be re-derived on recent windows, per pair, and monitored for
   feature drift; a single frozen threshold from three days earlier is not safe.
5. **Light injections are not free.** At the F1 cut heavy episodes are caught
   28/28; one light-injected window (ADAUSDT, 5.1% synthetic trade share) is
   missed. The held-out sample is only 144 windows / 50 positives, so one
   window moves recall by 2 points.
6. **What we would not claim:** these AUCs do not transfer to real wash trading.
   The injection is stylized and intentionally detectable through round lots;
   a real manipulator using randomized sizes and non-alternating sides would
   defeat `round_lot_share` and `self_match_rate`.

## Caveats

- Labels describe synthetic injections into real trades, not confirmed market
  manipulation; the real tape itself is unlabeled.
- Injection is strong and stylized (round lots, alternating sides, 1–4 s spacing,
  constant price); indicator rankings are specific to this design.
- Benford's law assumes unconstrained naturally occurring numbers; exchange lot
  and tick constraints make it a weak baseline.
- `volume_price_ratio` has a 20 bps return floor and is noisy when hourly return
  is near zero; it is pair-normalized with train medians only.
- Test is small (144 windows, 50 positives, 2 days, 3 pairs); single seed 25;
  no confidence intervals.
- Windows are hourly and pair-level; cross-hour or cross-pair coordinated wash
  trading is out of scope, as is any order-book data (aggTrades only).
- Realized volume shares exceed the nominal tier targets because of round-lot
  discretization (recorded ranges above).
- The chart is a dependency-free SVG generated in Python (no matplotlib).

## Reproduce

```bash
pip install -r requirements.txt
python3 scripts/fetch_data.py       # network: re-download 15 Binance Vision zips -> snapshot
python3 scripts/build_dataset.py    # seed 25: hourly indicators + injections + manifest
python3 -m src.run_analysis         # results.json + figures/indicator_auc.svg
python3 -m pytest -q                # 31 tests
```

## Tests (31 passed locally, ~1.5 s)

- **indicators:** first-digit boundaries and Benford chi²/MAD on a true Benford
  sample (chi² < 30) vs all-9s sample (chi² > 1000); round-lot ladder and
  non-round rejection; log-nearest round lot; entropy and duplicate-share maths;
  self-match rate (alternating same-size, wrong size/side, 2 s boundary,
  unsorted input); synthetic window aggregation (balanced flat window, price
  move and imbalance formulas).
- **metrics:** ROC-AUC/PR-AUC, confusion/FPR, F1 threshold and tie-break,
  train-only FPR quantile, summary blocks.
- **model:** train-only pair medians, unseen pair fallback, monotone documented
  transforms, logistic composite determinism and monotonicity in every feature,
  exclusion of label/injection metadata from model inputs.
- **dataset:** complete unique hourly grid, label/tier/manifest agreement,
  realized share ranges, indicator bounds, 7 clean windows reproduce the
  snapshot's trade count/buy count/quote volume, injected windows reconstruct
  exactly from snapshot + manifest episodes (counts, notional, round lot,
  balanced sides, in-hour times), time-disjoint train/test split, daily totals.
- **results:** schema, every indicator AUC recomputed from the committed CSV,
  composite refitted from the CSV reproduces ROC/PR/thresholds/confusion
  blocks, operating-point invariants, the threshold-drift finding
  (train ~5% FPR → test >15% FPR), intensity/pair/error counts consistent with
  the F1 block, chart exists/contains composite AUC, caveats present.

## Files

- `data/trades_snapshot.csv.gz` — real normalized Binance Vision trades (929,554 rows)
- `data/window_indicators.csv` — hourly indicators + labels (360 rows)
- `data/daily_summary.csv` — per pair-day means
- `data/injection_manifest.json` — injection parameters + 465 episode times
- `data/source_manifest.json` — source URLs, SHA256s, per-file row counts
- `scripts/fetch_data.py`, `scripts/build_dataset.py`
- `src/indicators.py`, `src/metrics.py`, `src/model.py`, `src/svg_chart.py`, `src/run_analysis.py`
- `results.json`, `figures/indicator_auc.svg`, `tests/` (31 tests)
