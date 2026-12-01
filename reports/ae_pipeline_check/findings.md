# Detector pipeline check: findings

**What this is:** a first end-to-end run of the detectors (`scripts/02_ae_pipeline_check.py`) on the S&P 500 copy bundled with `arch` (1999 to 2018), with anomalies injected into the 2016 to 2018 test block. It checks the code. It is **not** a thesis result: one market, untuned window and network size, DSE labelling rules not yet fixed.

**Setup:** GJR volatility model (validation rule), splits as in the first GARCH run. 18 injected events, seed 1042: 6 spikes (4.0 to 6.0 sigma), 6 level shifts (1.1 to 1.8 sigma per day, 23 days), 6 volatility bursts (f 2.2 to 2.6, 45 days); 74 of 754 test days anomalous. LSTM-AE: 20-day window, 8 hidden units, Adam 1e-3, batch 64, early stop on validation loss (patience 10, max 100 epochs), threshold = 99th percentile of validation scores. Seeds 0 to 4.

## Scores (mean over seeds, sd in brackets)

| Method | Event F1 | Point F1 | F1-PA | PA%K AUC | Flags |
|---|---|---|---|---|---|
| Raw z-score rule | 0.462 | 0.169 | 0.311 | 0.201 | 9 |
| GJR residual rule | 0.483 | 0.165 | 0.286 | 0.183 | 11 |
| Isolation forest (raw) | 0.157 (0.073) | 0.047 (0.017) | 0.160 (0.088) | 0.074 (0.026) | 18.2 |
| LSTM-AE (raw) | 0.375 (0.023) | 0.202 (0.025) | 0.387 (0.016) | 0.256 (0.026) | 32.8 |
| LSTM-AE (GJR-standardized) | 0.521 (0.033) | 0.246 (0.029) | 0.578 (0.096) | 0.317 (0.044) | 29.8 |

## By regime (cut at the 75th percentile of training sigma; 101 volatile test days, 3 of 18 events)

| Method | False alarms calm / volatile | Event recall calm / volatile |
|---|---|---|
| LSTM-AE (raw) | 1.3% / 14.9% | 0.33 / 1.00 |
| LSTM-AE (std) | 1.9% / 5.9% | 0.53 / 0.80 |

## What it shows
- Standardized input beats raw input on every F1 measure, and raw input raises about 2.5 times as many false alarms on volatile days. Direction matches H1; not yet evidence for it.
- The threshold rules beat the raw-input AE on event F1 (high precision, low recall).
- Isolation forest is weakest.
- Seed 0 by type: both AEs find 6/6 spikes; vol bursts std 5/6 vs raw 2/6; level shifts of 1 to 2 sigma almost never found (raw 1/6, std 0/6).
- Point adjustment roughly doubles the AEs' point-wise F1 (std 0.25 -> 0.58), the H3 gap.

## Problem to solve before the DSE runs
Validation reconstruction loss is a bad guide for choosing settings on daily returns. With 32 hidden units (more than the 20-day window) validation loss fell from 0.89 to 0.23 over 300 epochs on standardized inputs, a sign the network learns to copy noise, and so would reconstruct anomalies too. With 8 units it still fell, 0.90 to 0.68. Nine of ten reported runs hit the 100-epoch cap. Options: keep a hard bottleneck and fix epochs; or choose window, size and epochs by event F1 on the validation block with its own injected anomalies (separate seed). The second treats injected anomalies as a tuning signal, which Section 3.7.3 currently rules out for training only; the team should decide.
