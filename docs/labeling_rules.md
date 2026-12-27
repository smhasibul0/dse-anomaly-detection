# Labelling rules for the DSE

Status: FINAL since 27 December 2026. The sources were checked that day and Hasib accepted the list, before any detector was
scored on the DSE test block (January 2023 to 2 December 2026). Nothing here changes from now on. The event-selection rule in
section 2 was written before the search for events began.

Results are always reported per label source. The three sources are never pooled into one score.
Sources 1 and 2 are scored on the clean series, source 3 on the copy with injected anomalies.

## 1. Statistical labels
A day is anomalous if its AR(1)-EGARCH standardized residual exceeds the two-sided cut-off for a tail probability of
0.002 under the fitted Student-t (|z| > 3.60). Parameters are fitted on the training block and frozen
(`config.yaml`: `garch`, `labels_first_look`). These labels are the threshold rule itself, so they are not used to
score that rule or the magnitude score on standardized returns, which is the same rule with another cut-off. Every other
detector on standardized inputs also has an advantage on these labels, because they come from the same residuals.

## 2. Known market events
### What goes in
An event is included if **all** of these hold:
1. A published source gives its calendar date. The source is recorded with the event.
2. It concerns the whole market or the whole country, not one company or sector.
3. It is one of these types:
   - **regulation**: an order that imposes, lifts or reimposes floor prices for at least 100 securities; an order that
     changes the daily price limit for all securities; an unscheduled closure of the exchange for at least two trading
     days in a row, dated by its reopening
   - **politics**: a general election; a change of government; the start of a nationwide curfew, government lockdown or
     opposition blockade campaign. Only the first day of a campaign or wave counts. One- or two-day strikes (hartals) and
     one-day programmes called by a party do not count
   - **economy**: a change of regime in lending-rate or exchange-rate policy, dated by the central bank's announcement
     (not routine rate changes or yearly budgets)
   - **global**: a shock outside Bangladesh after which news agencies reported large moves in stock markets on several
     continents and tied them to it. The start of a crisis counts, and so do its ceasefires, deals and breakdowns if they
     pass the same test
   - **disaster**: an attack, accident or epidemic for which the government declared national mourning, or the first
     confirmed cases of a pandemic in Bangladesh. Deaths from illness do not count

If a measure was announced before it took effect, the announcement is the event.

These definitions were made more precise on 26 December 2026, after the first searches and before the list was written.
Events that were considered and left out are listed in `labels/dse_events_excluded.csv` with the reason.

An event that meets the rule stays in even if the DSEX hardly moved, and a large DSEX move is **not** a reason to add one.

### Market reports, kept separate
Days that the press reported as a record, or as the largest in at least two years,
rise or fall of the DSEX are listed as type
**market_report**. They were chosen because the price moved, so a price-based detector finds them more easily.
Scores are given without them (main result) and with them.

### Which days are labelled
- Reaction day: the first trading day on which prices could react. That is the same day if the news was public before
  the close, otherwise the next trading day. The close is taken as 14:30 Dhaka time. If the time is not known, the same day is used.
- Label: the reaction day and the next trading day.
- A market report labels only the day of the move.
- Events whose labelled days overlap or touch are joined into one event.
- Trading days are the days with a DSEX value.

### How detectors are scored on known events
The list cannot be complete, so a flag on another day is not always a false alarm and F1 is too low by an unknown amount.
The main measure is the number of events caught (at least one labelled day flagged) minus the number expected by chance.
Chance is the mean number caught when the whole sequence of flags is moved by every possible number of days, the end
wrapping round to the start, which keeps the number of flags and their clustering. The share of shifts that catch at least as
many events is given as well, and so is the number expected if the same number of flags were scattered at random. One detector does better than another on known events if its difference is larger by at least three events; smaller gaps are
reported but not taken as evidence, because the test block has only 23 events (added on 27 December 2026 after the validation
check, before any test score). F1 is
reported as a second number. Fixed on 27 December 2026, before any detector was scored on known events.

While `known_events.final` in `config.yaml` is false, `scripts/03_transfer.py` refuses to score the DSE test block.

### Known limits
Claude, an AI assistant, drafted the list from press reports. The plan was that a team member would then check it against the
sources. The team asked Claude to do the check instead, on 27 December 2026. It is therefore a second reading by the
same reader and not an independent check. The columns `checked_by` and `check_result` in `labels/dse_events.csv` record it.
The check opened every source and compared date, time and type with the rules above. No event was added or removed and no
labelled day changed. Eleven entries got a new main source, because the old page no longer opened or did not state what the rule
needs. Nine entries needed a judgement, marked "Judgement" in `check_result`. The dates of nine of the eleven BSEC orders in the
list match the list of orders on the BSEC website (https://www.sec.gov.bd/act-rules-and-regulations). The orders of 18 January
2024 and 28 August 2024 were not seen there and rest on press reports. The orders themselves are scans and could not be read.

When drafting, Claude had already seen the list of DSEX moves above 4%
(`dse_split_report.py`) and the first-look flags for 2013 to 2022, so the draft is not fully blind to prices. The type rule above
is there to limit that. The scoring on known events was checked on the validation block on 27 December 2026, before the list
was final. Only totals were looked at, but the first version also gave the total with market reports, which showed whether
the one market report in that block was caught. No entry was changed because of it. Market reports before 2020 were not searched for systematically. The BSEC list of orders shows one
order before 2020 that may belong in the list (13 May 2015, see `labels/dse_events_excluded.csv`). The list is therefore likely to be less
complete for 2013 to 2019. The test block starts in 2023 and is not affected.

## 3. Injected anomalies
Settings in `config.yaml` (`injection`, `volume`): six events of each type (spike, level shift, volatility burst) in
the test block, at least 20 clean days apart, seed 1042. Half of each type also raise volume. Scores are
given separately for events with and without a rise in volume.

## Regimes
Floor-price days (19 March 2020 to 17 June 2021, 31 July 2022 to 18 January 2024) are a separate regime. Every DSE result
is given with and without them. An event belongs to the group of its first labelled day and is never split. Training data and
thresholds are the same in both cases; only the scoring changes.

## DSE notices on single stocks (second test, 27 December 2026)

`labels/stock_notices.csv` lists the days on which the DSE let one of the 20 stocks trade without a price limit after a company declaration. The
notice day and the next trading day are labelled. Collected on 27 December 2026, before any stock test day was scored. Column `basis`:

- `notice`: the text of the DSE notice was seen in a public news archive (21)
- `company`: dated from the company's own statement (4)
- `press`: dated from a press report of the disclosure (12)
- `news service`: dated from the entry in a financial news service, which appears on the evening before the notice day (4)

Active Fine Chemicals has published no results since 2023 and has no entry. The list may be incomplete. It holds dates and links only, no prices.
