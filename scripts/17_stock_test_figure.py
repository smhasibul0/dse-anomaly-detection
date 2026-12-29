"""Figure for thesis Section 4.7: every detector on the test days of 20 stocks, from the saved results only.

    python scripts/17_stock_test_figure.py [test|dry]   # writes reports/stocks/<step>/stock_test.png,
                                                        # and for the test a copy in thesis/chapter4/figures/
"""
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ROWS = [("threshold rule", "Threshold rule*"), ("magnitude", "Magnitude score"), ("linear AE", "Linear autoencoder"),
        ("isolation forest", "Isolation forest"), ("stock-trained", "LSTM, stocks only"), ("zero-shot", "LSTM, zero-shot"),
        ("fine-tuned", "LSTM, fine-tuned")]
LOOK = {"raw": ("Raw returns and volume", "#B8651B", "s", -0.17), "std": ("Standardized returns and volume", "#1F5FA8", "o", 0.17)}


def draw(out):
    s = pd.read_csv(out / "summary.csv").set_index(["setting", "input"])
    n = pd.read_csv(out / "notices_summary.csv")
    n = n[n.labels == "all notices"].set_index(["setting", "input"])
    days = pd.read_csv(out / "counts.csv")
    injected = int(days[(days.setting == "magnitude") & (days.input == "raw")].events.sum())
    fig, axes = plt.subplots(1, 2, figsize=(5.75, 3.3), sharey=True, layout="constrained")
    for ax, df, cols, label in ((axes[0], s, ("event_f1", "event_f1_low", "event_f1_high"), f"Event-based F1, {injected} injected events"),
                                (axes[1], n, ("share_beyond_chance", "low", "high"), f"Share caught beyond chance, {int(n.events.max())} notices")):
        for i, (key, _) in enumerate(ROWS):
            for inp, (name, colour, marker, dy) in LOOK.items():
                m, lo, hi = df.loc[(key, inp if key == "threshold rule" else inp + "+vol"), list(cols)].astype(float)
                ax.plot([lo, hi], [i + dy] * 2, color=colour, lw=1.1, zorder=2)
                ax.scatter(m, i + dy, s=26, color=colour, marker=marker, zorder=3, label=name if i == 0 else None)
        ax.axhline(3.5, color="#B5B5B5", lw=0.6, zorder=1)
        ax.grid(axis="x", color="#E3E3E3", lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.set_xlabel(label)
    axes[0].set_yticks(range(len(ROWS)), [r[1] for r in ROWS])
    axes[0].set_ylim(len(ROWS) - 0.45, -0.55)
    top = np.ceil((s.event_f1_high.max() + 0.02) * 10) / 10
    axes[0].set_xlim(0, top)
    axes[0].set_xticks(np.arange(0, top + 0.01, 0.1))
    axes[1].axvline(0, color="#6B6B6B", lw=0.8, zorder=1)
    axes[1].margins(x=0.06)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False)
    return fig


STYLE = {"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 8, "legend.fontsize": 8,
         "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight"}

if __name__ == "__main__":
    plt.rcParams.update(STYLE)
    step = sys.argv[1] if len(sys.argv) > 1 else "test"
    out = ROOT / "reports" / "stocks" / step
    draw(out).savefig(out / "stock_test.png")
    if step == "test":
        shutil.copy(out / "stock_test.png", ROOT / "thesis" / "chapter4" / "figures" / "stock_test.png")
    print(f"saved {(out / 'stock_test.png').relative_to(ROOT)}")
