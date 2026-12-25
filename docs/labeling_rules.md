# Labelling rules for the DSE (DRAFT)

Status: draft, 26 December 2026. The event-selection rule in section 2 was written before the search for events began.
The rules become final when the team has checked `labels/dse_events.csv`; from then on nothing here changes, and
only then is any detector scored on the DSE test block (January 2023 to 2 December 2026).

Results are always reported per label source. The three sources are never pooled into one score.

## 1. Statistical labels
A day is anomalous if its AR(1)-EGARCH standardized residual exceeds the two-sided cut-off for a tail probability of
0.002 under the fitted Student-t (|z| > 3.60). Parameters are fitted on the training block and frozen
(`config.yaml`: `garch`, `labels_first_look`). These labels are the threshold rule itself, so they are not used to
score that rule.

## 2. Known market events
### What goes in
An event is included if **all** of these hold:
1. A published source gives its calendar date. The source is recorded with the event.
2. It concerns the whole market or the whole country, not one company or sector.
3. It is one of these types:
   - **regulation**: an order that changes how all or most listed securities trade (floor prices imposed, lifted or
     reimposed for at least 100 securities; a change of the daily price limit for all securities; an unscheduled
     closure of the exchange, dated by its reopening)
   - **politics**: a general election, a change of government, or the start of a nationwide curfew, shutdown or
     blockade
   - **economy**: a change of regime in monetary or exchange-rate policy (not routine rate changes or yearly budgets)
   - **global**: a shock outside Bangladesh that the press reported as moving markets worldwide
   - **disaster**: an attack or accident of national importance

An event that meets the rule stays in even if the DSEX hardly moved, and a large DSEX move is **not** a reason to add one.

### Market reports, kept separate
Days that the press reported as a record or multi-year largest rise or fall of the DSEX are listed as type
**market_report**. They were chosen because the price moved, so a price-based detector finds them more easily.
Scores are given without them (main result) and with them.

### Which days are labelled
- Reaction day: the first trading day on which prices could react. That is the same day if the news was public before
  the close, otherwise the next trading day. If the time is not known, the same day is used.
- Label: the reaction day and the next trading day.
- Events whose labelled days overlap or touch are joined into one event.
- Trading days are the days with a DSEX value.

### Known limits
The list was drafted by Claude from press reports and has to be checked by a team member against the sources. Whoever
drafts or checks it should not look at detector output. When drafting, Claude had already seen the list of DSEX moves above 4%
(`dse_split_report.py`) and the first-look flags for 2013 to 2022, so the draft is not fully blind to prices. The type rule above
is there to limit that.

## 3. Injected anomalies
Settings in `config.yaml` (`injection`, `volume`): six events of each type (spike, level shift, volatility burst) in
the test block, at least 20 clean days apart, seed 1042. Half of each type also raise volume. Scores are
given separately for events with and without a rise in volume.

## Regimes
Floor-price days (19 March 2020 to 17 June 2021, 31 July 2022 to 18 January 2024) are a separate regime. Every DSE result
is given with and without them.
