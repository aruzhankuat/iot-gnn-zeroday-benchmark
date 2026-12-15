"""Regenerate the paper's cross-dataset F1 figure from the saved summaries."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent / "results"
order = ["Flat-LR", "Random Forest", "Graph-1hop", "Graph-FP32", "Graph-INT8"]
syn = pd.read_csv(root / "synthetic/summary.csv").set_index("model")
real = pd.read_csv(root / "bot_iot/summary.csv").set_index("model")
x = np.arange(len(order))
fig, ax = plt.subplots(figsize=(6.4, 3.0))
ax.bar(x - .19, syn.loc[order, "f1"], .38, label="Synthetic")
ax.bar(x + .19, real.loc[order, "f1"], .38, label="BoT-IoT")
ax.set_xticks(x, ["Flat-LR", "RF", "1-hop", "FP32", "INT8"])
ax.set_ylabel("Mean attack-class F1")
ax.set_ylim(0, 1.10)
ax.legend(ncol=2, loc="upper left", fontsize=9)
fig.tight_layout()
fig.savefig(root / "bot_iot/comparison.pdf")
fig.savefig(root / "bot_iot/comparison.png", dpi=240)
plt.close(fig)
