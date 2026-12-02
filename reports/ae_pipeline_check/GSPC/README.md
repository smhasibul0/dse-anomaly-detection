# Detector pipeline check on downloaded S&P 500 data (2010 to 2025)

Copied from the same Colab run as `reports/transfer/NSEI/` (2 December 2026, T4 GPU). Command: `python scripts/02_ae_pipeline_check.py --ticker "^GSPC"`. Splits: train to 2018, validation 2019 to 2021, test 2022 to 2025; volatility model chosen on validation: GARCH. Per-seed results, figure and event list are in Drive.

Preliminary, not a thesis result. Written up in thesis Section 4.4.
