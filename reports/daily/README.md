# Daily detector: replay of 2021 and 2022

The magnitude score on volatility-adjusted returns and volume, run one day at a time (`scripts/daily_detector.py`),
compared with the thesis code that works on the whole series at once. Command: `python scripts/19_daily_replay.py`, 29 December 2026.

| Check | Days | Alarms, daily / thesis | Decided differently |
|---|---|---|---|
| 2021 and 2022, one run per day | 484 | 5 / 5 | 0 |
| 20 altered copies of the same days (tuning seeds 2042 to 2061) | 9,680 | 249 / 249 | 0 |

- The price file is cut at 31 December 2022 before anything is calculated. No test day and no later day was read or scored.
- The replay shows that the daily version does the same as the thesis version. It is no evidence of how good the detector is:
  the alarm limit was set on these same 484 days, so about 1% of them have to be alarms.
- The alarm limit is 11.352559; the test run used 11.352585. The difference is the start value of the volatility filter
  (thesis Section 3.14). It changes no decision in the replay or in the saved test scores.
- `replay.csv`: both scores of every day (no prices). `checks.csv`: the table above.

## Daily use

1. Agree on the rules of the fresh test, then set `daily.start` in `config.yaml` and run `scripts/19_daily_replay.py` once.
   Until then every day after 2022 is refused.
2. `python scripts/daily_detector.py warm-up dsex.csv --until <last trading day before the start>` brings the volatility and the
   volume average up to date without scoring.
3. After each close: `python scripts/daily_detector.py day 2027-01-31 --close 5123.45 --volume 412345678`

The script refuses a day before the market has closed, a day out of order, a missing trading day (say `--closed` if it was a holiday),
yesterday's numbers again, and an index move above 10% or a volume 30 times off (say `--confirm` after checking). It needs the
DSE's total volume in shares. Its state and log hold DSE data and stay in `data/interim/daily/`, outside git.
