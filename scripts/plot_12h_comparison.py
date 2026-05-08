"""Plot 12h horizon: LSTM vs TimeLLM separately, 2x3 layout."""
import json
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "legend.framealpha": 0.9,
    "axes.grid": False,
    "lines.linewidth": 1.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data" / "output" / "chap3"
OUT = DATA

with open(DATA / "predictions.json") as f:
    preds = json.load(f)

targets = ["Load", "PV", "Price"]
ylabel_map = {"Load": "Power (kW)", "PV": "Power (kW)", "Price": "Price (CNY/kWh)"}
steps = 48  # 12h

fig, axes = plt.subplots(2, 3, figsize=(13, 6))

for col, target in enumerate(targets):
    gt = np.array(preds["gt"][target])[:steps]
    lstm_pred = np.array(preds["lstm"][target])[:steps]
    timellm_pred = np.array(preds["timellm"][target])[:steps]
    x = np.arange(steps) * 15  # minutes

    # Row 0: LSTM
    ax = axes[0, col]
    ax.plot(x, gt, color="#888888", lw=1.0, label="Ground Truth")
    ax.plot(x, lstm_pred, color="#D62728", lw=1.6, label="LSTM")
    ax.set_title(f"{target} — LSTM (12h)")
    ax.set_ylabel(ylabel_map[target])
    ax.legend(loc="upper left")
    if col == 1:
        ax.set_xlabel("")

    # Row 1: TimeLLM
    ax = axes[1, col]
    ax.plot(x, gt, color="#888888", lw=1.0, label="Ground Truth")
    ax.plot(x, timellm_pred, color="#1F77B4", lw=1.6, label="Time-LLM")
    ax.set_title(f"{target} — Time-LLM (12h)")
    ax.set_ylabel(ylabel_map[target])
    ax.set_xlabel("Time (min)")
    ax.legend(loc="upper left")

fig.suptitle("12h Horizon Prediction — LSTM vs Time-LLM", fontsize=13, fontweight="bold", y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.97])

pdf_path = OUT / "12h_comparison.pdf"
with PdfPages(str(pdf_path)) as pdf:
    pdf.savefig(fig, bbox_inches="tight")

png_path = OUT / "12h_comparison.png"
fig.savefig(str(png_path), dpi=200, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {png_path}")
print(f"Saved: {pdf_path}")
