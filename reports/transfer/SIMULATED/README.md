# Transfer code check (simulated target)

Output of `python scripts/03_transfer.py --bundled-source --simulated-target`: source = S&P 500 copy bundled with `arch` (1999 to 2018); target = a simulated GJR-GARCH series with Student-t errors and moves capped at +/-10% (`src/market.py: simulated_target`).

This only shows that the transfer code runs end to end: zero-shot, fine-tuned and target-only models for raw and standardized inputs, seeds 0 to 4, thresholds from the target validation block, injected anomalies in the target test block, regime split and input-shift distances. **The numbers are not results and are not in the thesis.** A simulated market is not the DSE, and one source index is not the planned pool.

Real runs: `python scripts/03_transfer.py --target ^NSEI` (India fallback, available now) or `--target DSE` once `splits.dse` is set in `config.yaml`.
