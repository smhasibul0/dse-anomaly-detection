# Transfer to NIFTY 50 (India fallback): first run on downloaded data

Copied from Hasib's Colab run of `notebooks/01_colab_detector.ipynb` on 2 December 2026 (T4 GPU). The notebook open in Colab was the earlier copy that clones branch `claude/lstm-autoencoder` (8fbc11e); `src/`, `scripts/` and `config.yaml` are identical there and on `main` (ca0d277), so the results are the same for either, saved by the notebook to `MyDrive/dse-anomaly/saved_reports/`. Command: `python scripts/03_transfer.py --target "^NSEI" --sources "^GSPC" "^FTSE" "^GDAXI" "^N225"`. Figure and injected-event list are in Drive, not here.

Data: Yahoo Finance daily closes, 2010 to 2025. Splits: train to 2018, validation 2019 to 2021, test 2022 to 2025. 18 injected events in 987 test days (seed 1042).

Preliminary, not a thesis result: India is the fallback market, not the DSE; one injection draw; window and network size untuned. Written up in thesis Section 4.4.
