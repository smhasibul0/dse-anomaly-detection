# Volatility-aware anomaly detection: global markets to DSE

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/smhasibul0/dse-anomaly-detection/blob/main/notebooks/00_colab_setup.ipynb)

Starter repo for the project *Volatility-Aware Deep Anomaly Detection for Emerging-Market Stocks: Transfer from Global Markets to the Dhaka Stock Exchange*.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/01_first_garch.py
```

### Colab

Click the badge above, or open `notebooks/00_colab_setup.ipynb` in Colab. Set `REPO_URL` in the first cell. For a private repo, also add a GitHub token as a Colab secret named `GITHUB_TOKEN`. Then run all cells. The notebook clones the repo, installs requirements, fixes the seed, mounts Google Drive, pulls and checks the DSE data, and runs the first GARCH fit on `^GSPC`.

For the detector, open `notebooks/01_colab_detector.ipynb` instead ([open in Colab](https://colab.research.google.com/github/smhasibul0/dse-anomaly-detection/blob/main/notebooks/01_colab_detector.ipynb)). It downloads every dataset to Drive (global indices via `scripts/fetch_global.py`, DSE via `scripts/fetch_dse.py` plus QC), reproduces the thesis pipeline check on the bundled S&P 500 (`--bundled`), and runs the volatility models and the LSTM autoencoder pipeline check on each index in `RUN_TICKERS`.

Data is kept in `MyDrive/dse-anomaly/data/` so it survives between sessions. Scripts find it through the `PROJECT_DATA_DIR` environment variable. Without that variable, they use `./data`.

## Layout

```
config.yaml           all run settings (seed, dates, splits, GARCH options)
data/raw|interim|processed   see data/README.md; data is not committed
src/paths.py          data location (PROJECT_DATA_DIR or ./data)
src/seeds.py          set_seed() and rng(); see docs/seed_policy.md
src/data.py           download (yfinance, with offline fallback), log returns, time splits
src/garch.py          GARCH / EGARCH / GJR fit on train, frozen-param filter, diagnostics
scripts/fetch_dse.py  pull DSEX + DSE stocks (bdshare, unadjusted)
scripts/qc_dse.py     DSE quality report, bonus-adjustment detection, back-adjusted prices
scripts/04_dse_volatility.py  DSEX mean equation, volatility model and re-fit scheme (train + validation only)
scripts/05_tune_detector.py   window and hidden size, chosen on DSEX validation with injected anomalies
scripts/06_ae_vs_magnitude.py autoencoder score against the plain size of the move (returns only)
scripts/07_network_vs_baselines.py  LSTM against the magnitude score and a linear autoencoder, with volume
scripts/08_event_labels.py    known-event list to labelled trading days (dates only, no prices)
scripts/09_floor_price_validation.py  validation scores with and without floor-price days
labels/                       known events, events left out, labelled days; DSE notices on single stocks; rules in docs/labeling_rules.md
scripts/10_real_labels_validation.py  scoring against known events and statistical labels, checked on validation
scripts/11_read_dse_test.py   pre-set comparisons on the saved DSE test results (thesis Section 4.6)
scripts/12_dse_test_figure.py figure of the DSE test results
scripts/14_stock_data_check.py  quality of the stock dataset (Mendeley, version 4) and its bonus issues
src/stocks.py                 load that dataset, find bonus issues, correct raw closes
scripts/15_stock_test.py      second test on 20 stocks: tune (validation), dry (validation), test (once; refuses to run again)
scripts/16_read_stock_test.py pre-set comparisons, intervals over stocks and DSE notices (thesis Section 4.7)
scripts/17_stock_test_figure.py  figure of the stock test
scripts/18_interval_check.py  wider error ranges for both tests from the saved flags (thesis Section 4.8)
scripts/19_daily_replay.py   freeze one detector for daily use (daily/settings.json) and replay 2021 to 2022 one day at a time
scripts/daily_detector.py    score one trading day after the close; locked until daily.start is set (reports/daily/README.md)
src/panel.py                  stock series, inputs, injected anomalies inside the price limits, pooled scores, bootstrap
tests/test_panel.py           made-up cases with known answers for src/panel.py and src/stocks.py
tests/test_intervals.py       made-up cases for src/intervals.py
scripts/13_demo_page.py       offline page for the defence that runs the detectors in the browser (page itself not in git: it holds DSE data)
demo/                         template and example buttons of that page
src/labels.py                 known-event and statistical labels as day arrays
src/volume.py, src/baselines.py     volume input and volume anomalies; reference detectors
scripts/01_first_garch.py   first end-to-end GARCH run
reports/              tables and figures written by scripts
literature/literature_review.csv   shared reading table
docs/                 seed policy, DSE data sources, final labeling rules
notebooks/00_colab_setup.ipynb   Colab entry point
notebooks/01_colab_detector.ipynb  Colab: datasets to Drive, models and detector runs
notebooks/            otherwise exploration only; anything reused moves to src/
```

## What `01_first_garch.py` does

1. Downloads S&P 500 daily prices (yfinance, adjusted close) and computes percent log returns.
2. Splits **by date** into train / val / test (dates in `config.yaml`).
3. Fits GARCH(1,1), EGARCH(1,1,1) and GJR-GARCH(1,1,1) with Student-t errors **on train only**.
4. Runs the whole series through each model with the **training parameters frozen**, so val/test volatility never uses future data.
5. Residual checks per block: Ljung-Box on z and z² (lags 10, 20), ARCH-LM (lag 10), Jarque-Bera.
6. Picks the model with the validation rule in `config.yaml` (not by lowest BIC) and flags days where |z| exceeds the fitted Student-t two-sided 0.2% cutoff. Compares with a naive raw-return z-score using the same tail probability.

Outputs land in `reports/first_garch/` and `data/processed/`.

## Leakage rules (project-wide)

- Split by time, never randomly.
- Fit GARCH (and any scaler, threshold or normaliser) on train only.
- When scoring later periods, use rolling or expanding re-fits that only see past data.
- Write labeling rules in `docs/labeling_rules.md` and freeze them **before** training any detector.

## Team ownership (from the plan)

- Member 1: data collection, cleaning, labels
- Member 2: GARCH modelling and baselines
- Member 3: deep models, transfer experiments
