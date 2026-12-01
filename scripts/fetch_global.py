"""Download the global index data used as transfer sources (and the India fallback).

Run on a laptop or Colab (needs access to Yahoo Finance):
    python scripts/fetch_global.py            # every index in config.yaml
    python scripts/fetch_global.py ^FTSE      # just one

Each index is saved once to data/raw/<TICKER>_<start>_<end>.csv (adjusted close), the
same cache the analysis scripts read, so later runs need no network. Writes
data/raw/global_inventory.csv with the span and row count of each series.
"""
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_prices  # noqa: E402
from src.paths import RAW  # noqa: E402

cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
d = cfg["data"]
tickers = sys.argv[1:] or d["global_indices"] + [d["fallback_index"]]

rows = []
for t in tickers:
    try:
        s, source = load_prices(t, d["start"], d["end"], allow_offline_fallback=False)
        s = s.dropna()
        rows.append({"ticker": t, "source": source, "first": s.index[0].date(), "last": s.index[-1].date(),
                     "rows": len(s), "file": f"{t.strip('^')}_{d['start']}_{d['end']}.csv"})
        print(f"[ok] {t}: {len(s)} rows, {s.index[0].date()} to {s.index[-1].date()}")
    except Exception as exc:
        rows.append({"ticker": t, "source": "FAILED", "first": None, "last": None, "rows": 0, "file": str(exc)[:80]})
        print(f"[failed] {t}: {exc}")

RAW.mkdir(parents=True, exist_ok=True)
inv = pd.DataFrame(rows)
inv.to_csv(RAW / "global_inventory.csv", index=False)
print("\n", inv.to_string(index=False))
