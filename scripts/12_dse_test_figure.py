"""Figure for thesis Section 4.8: every detector on the DSE test block, from the saved results only.

    python scripts/12_dse_test_figure.py    # writes thesis/chapter4/figures/dse_test.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "transfer" / "DSEX"
ROWS = [("threshold rule", "Threshold rule*"), ("magnitude", "Magnitude score"), ("linear AE", "Linear autoencoder"),
        ("isolation forest", "Isolation forest"), ("target-only", "LSTM, DSE only"), ("zero-shot", "LSTM, zero-shot"),
        ("fine-tuned", "LSTM, fine-tuned")]
LOOK = {"raw": ("Raw returns and volume", "#B8651B", "s", -0.17), "std": ("Standardized returns and volume", "#1F5FA8", "o", 0.17)}


def draw():
    inj = pd.read_csv(OUT / "results_per_seed.csv")
    real = pd.read_csv(OUT / "real_labels_per_seed.csv")
    known = real[(real.source == "known events") & (real.days == "all")]
    fig, axes = plt.subplots(1, 2, figsize=(5.75, 3.3), sharey=True, layout="constrained")
    for ax, df, col, label in ((axes[0], inj, "event_f1", "Event-based F1, 18 injected events"),
                               (axes[1], known, "excess", "Known events caught beyond chance, of 23")):
        for i, (key, _) in enumerate(ROWS):
            for inp, (name, colour, marker, dy) in LOOK.items():
                x = df[(df.setting == key) & (df.input == (inp if key == "threshold rule" else inp + "+vol"))][col].to_numpy()
                if len(x) > 1:       # one small point per model seed, spread evenly
                    ax.scatter(x, i + dy + np.linspace(-0.09, 0.09, len(x)), s=7, color=colour, alpha=0.45, linewidths=0, zorder=2)
                ax.scatter(x.mean(), i + dy, s=30, color=colour, marker=marker, zorder=3, label=name if i == 0 else None)
        ax.axhline(3.5, color="#B5B5B5", lw=0.6, zorder=1)
        ax.grid(axis="x", color="#E3E3E3", lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.set_xlabel(label)
    axes[0].set_yticks(range(len(ROWS)), [r[1] for r in ROWS])
    axes[0].set_ylim(len(ROWS) - 0.45, -0.55)
    axes[0].set_xlim(0, 0.7)
    axes[0].set_xticks(np.arange(0, 0.71, 0.1))
    axes[1].set_xlim(-0.7, 7)
    axes[1].set_xticks(range(0, 8))
    axes[1].axvline(0, color="#6B6B6B", lw=0.8, zorder=1)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False)
    return fig


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 8, "legend.fontsize": 8,
                         "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
    f = draw()
    f.savefig(ROOT / "thesis" / "chapter4" / "figures" / "dse_test.png")
    print("saved thesis/chapter4/figures/dse_test.png")
