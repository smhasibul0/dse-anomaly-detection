# First GARCH run: findings

**Data used:** S&P 500 adjusted close, 1999-01-05 to 2018-12-31 (5,030 returns). Yahoo Finance was unreachable from the cloud sandbox, so the script fell back to the copy bundled with the `arch` package. On your laptop/Colab it will pull ^GSPC 2010 to 2025 from yfinance with the date splits in `config.yaml`.

**Splits (by date):** train 1999 to 2012 (3,520 days, includes 2008), val 2013 to 2015 (756), test 2016 to 2018 (754).

## Model fit on train (Student-t errors)

| Model | Log-lik | BIC | Persistence | Leverage | t dof |
|---|---|---|---|---|---|
| GARCH(1,1) | -5230.7 | 10502.1 | α+β = 0.996 | n/a | 8.3 |
| EGARCH(1,1,1) | -5159.7 | **10368.5** | β = 0.986 | γ = -0.137 | 9.5 |
| GJR(1,1,1) | -5165.8 | 10380.6 | α+β+γ/2 = 0.991 | γ = 0.142, α ≈ 0 | 10.4 |

Both asymmetric models beat plain GARCH by about 120 BIC points: negative shocks raise volatility much more than positive ones. GJR's α is essentially zero, so in that model only down days feed volatility.

## Residual adequacy (p-values, >0.05 means no leftover structure)

| Model / block | LB z (10) | LB z² (10) | ARCH-LM (10) |
|---|---|---|---|
| GARCH train / val / test | 0.03 / 0.34 / 0.59 | 0.004 / 0.004 / 0.12 | 0.005 / 0.009 / 0.13 |
| EGARCH train / val / test | 0.02 / 0.34 / 0.25 | 0.001 / 0.23 / **<1e-9** | 0.001 / 0.21 / **<1e-6** |
| GJR train / val / test | 0.06 / 0.36 / 0.58 | 0.008 / 0.50 / 0.35 | 0.008 / 0.42 / 0.37 |

- On train, all three leave a little ARCH structure (p < 0.01). That is common with a sample containing 2008; a richer spec (e.g. GARCH(2,1) or a skewed-t) may clear it.
- **The BIC winner (EGARCH) is the worst out of sample:** on the 2016 to 2018 test block its squared residuals are strongly autocorrelated. GJR passes on val and test. Lesson for the paper: select the volatility model on validation diagnostics, not training BIC alone.
- Jarque-Bera rejects normality everywhere (expected; that is why Student-t is used).

## Model selection (validation only)

Rule (in `config.yaml`, set after this run, applied unchanged to DSE): a model passes if every Ljung-Box (z, z²) and ARCH-LM p-value on the validation block is above 0.05; among passing models, keep the one whose smallest validation p-value is largest. GARCH fails on val (min p 0.004). EGARCH (0.21) and GJR (0.36) both pass, so **GJR** is chosen. Note: validation alone does not catch EGARCH's test failure; the rule picks GJR by margin.

## First-look statistical labels (GJR residuals)

Rule: flag a day if |z| exceeds the fitted Student-t two-sided 0.2% cutoff (|z| > 3.68 for GJR, ν = 10.4). Compared with a naive z-score on raw returns using the same tail probability (|z| > 3.09). About 10 flags expected over 5,030 days if the model were exact.

| | Flags | In 2008, 2009, 2011 |
|---|---|---|
| Raw-return z-score | 54 | 41 (76%; 25 in 2008 alone) |
| GJR-standardized | 9 | 0 |

- All 9 GJR flags are falls. Largest: 2007-02-27 (Shanghai sell-off, z = -6.8), 2016-06-24 (Brexit, -6.2), 2018-10-10 (-5.9). The raw rule flags none of these.
- Both rules flag 2000-04-14 and 2018-02-05.
- GJR misses 2008-09-29 (TARP vote, log return -9.2%): volatility was already 2.6%, so z = -3.58, just inside the cutoff. Known-event labels are needed for days like this.
- An earlier version of this run used EGARCH (the training-BIC winner) and gave 17 flags, 8 in the test years. It is superseded.

**Caveat:** 5 of the 9 GJR flags fall in the 754 test days, where about 1.5 would be expected. With parameters frozen since 2012, filtered volatility in 2017 fell below anything seen in training, so ordinary moves look extreme (a 1.8% fall on 2017-05-17 gives z = -4.1). Compare frozen vs rolling/expanding re-fits on validation before freezing statistical labels.

## Next steps this suggests
1. Add an expanding-window re-fit (e.g. yearly) and compare flag counts with the frozen filter on validation.
2. Re-check the GJR choice on DSE data with the same selection rule.
3. Draft `docs/labeling_rules.md` (threshold, event list, injection protocol, re-fit scheme) and freeze it before Phase 3.
