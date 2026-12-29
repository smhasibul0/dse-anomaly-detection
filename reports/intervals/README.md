# Wider error ranges for both DSE tests

Made by `scripts/18_interval_check.py` on 29 December 2026 from the saved flags of the two tests. No detector was run.
The ranges were added after both tests had been read, and they do not replace the verdicts of the pre-set rules.
Method: thesis Section 3.13. Results: thesis Section 4.8.

- `comparisons.csv`: gaps between detectors with 95% ranges, by what was resampled (`stocks`, `months`, `stocks and months`) and block (`M` months, `Q` quarters)
- `detectors.csv`: event F1 and false alarms on volatile days of every detector
- `labels.csv`: known events (index) and DSE notices (stocks) caught beyond chance
- `coverage.csv`: how often each kind of range holds the truth in simulated data
