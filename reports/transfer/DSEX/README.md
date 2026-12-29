# DSE test run (one run, 27 December 2026)

Command: `python scripts/03_transfer.py --target DSE` at commit 109d0a7, CPU, 26 minutes. Sources: S&P 500, FTSE 100, DAX, Nikkei 225.
Test block: 940 trading days, 1 January 2023 to 2 December 2026. The event list, labelling rules, settings and reading rules were final before the run.
The test block must not be used to choose anything from here on.

- `results_per_seed.csv`, `summary.csv`: scores on the 18 injected events; `*_without_floor_days.csv`: the same without floor-price days
- `real_labels_*.csv`: known events and statistical labels, compared with chance
- `regimes.csv`: false alarms and recall on calm, volatile and floor-price days
- `flags.csv`, `test_days.csv`: every flagged day of every detector, and the labels of every test day (no prices)
- `reading.csv`: the pre-set comparisons, written by `scripts/11_read_dse_test.py`

Written up in thesis Section 4.6. Figure: `scripts/12_dse_test_figure.py`.
