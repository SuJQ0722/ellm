"""
Chapter 4 Visualization: Prediction Correction Effect (Cold Wave Scenario)

Generates a 2-row plot showing:
  - Row 1: Load — GT vs Baseline vs VLM-Corrected
  - Row 2: PV   — GT vs Baseline vs VLM-Corrected

With event boundary marked at step 16 (4h mark).
"""

import sys
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

_PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
DATA_PATH = Path(_PROJECT_ROOT) / "data" / "output" / "chap4" / "correction_data.json"
OUTPUT_DIR = Path(_PROJECT_ROOT) / "data" / "output" / "chap4"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral"],
    "font.sans-serif": ["STIXGeneral"],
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


def main():
    with open(DATA_PATH, "r") as f:
        data = json.load(f)

    gt_load = np.array(data["gt_event_load"])
    gt_pv = np.array(data["gt_event_pv"])
    base_load = np.array(data["baseline_load"])
    base_pv = np.array(data["baseline_pv"])
    corr_load = np.array(data["corrected_load"])
    corr_pv = np.array(data["corrected_pv"])
    event_start = data["event_start"]

    steps = len(gt_load)
    x = np.arange(steps)
    hours = x * 0.25

    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

    # --- Load ---
    ax = axes[0]
    ax.plot(hours, gt_load, color="#2CA02C", lw=1.8, label="Ground Truth")
    ax.plot(hours, base_load, color="#D62728", lw=1.4, ls="--", label="LSTM Baseline")
    ax.plot(hours, corr_load, color="#1F77B4", lw=1.4, ls="-", label="VLM Corrected")
    ax.axvline(event_start * 0.25, color="#999999", lw=0.8, ls=":", alpha=0.8)
    ax.text(event_start * 0.25 + 0.1, ax.get_ylim()[0] + 0.7 * (max(gt_load) - min(gt_load)),
            "Event onset", fontsize=7.5, color="#666666", va="center")
    ax.fill_betweenx([min(gt_load) * 0.9, max(gt_load) * 1.05],
                     event_start * 0.25, hours[-1],
                     alpha=0.04, color="#D62728")
    ax.set_ylabel("Load (kW)")
    ax.set_title("Load Prediction — Cold Wave Scenario")
    ax.legend(loc="upper left")

    # --- PV ---
    ax = axes[1]
    ax.plot(hours, gt_pv, color="#2CA02C", lw=1.8, label="Ground Truth")
    ax.plot(hours, base_pv, color="#D62728", lw=1.4, ls="--", label="LSTM Baseline")
    ax.plot(hours, corr_pv, color="#1F77B4", lw=1.4, ls="-", label="VLM Corrected")
    ax.axvline(event_start * 0.25, color="#999999", lw=0.8, ls=":", alpha=0.8)
    ax.text(event_start * 0.25 + 0.1, max(gt_pv) * 0.6,
            "Event onset", fontsize=7.5, color="#666666", va="center")
    ax.fill_betweenx([min(gt_pv) - 5, max(gt_pv) * 1.1],
                     event_start * 0.25, hours[-1],
                     alpha=0.04, color="#D62728")
    ax.set_ylabel("PV Power (kW)")
    ax.set_xlabel("Time (hours)")
    ax.set_title("PV Prediction — Cold Wave Scenario")
    ax.legend(loc="upper left")

    fig.suptitle("Semantic-Enhanced Prediction Correction (Cold Wave)",
                 fontsize=12, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    pdf_path = OUTPUT_DIR / "correction_comparison.pdf"
    with PdfPages(str(pdf_path)) as pdf:
        pdf.savefig(fig, bbox_inches="tight")

    png_path = OUTPUT_DIR / "correction_comparison.png"
    fig.savefig(str(png_path), dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {pdf_path}")
    print(f"Saved: {png_path}")

    metrics = data["metrics"]["cold_wave"]
    print(f"\nMetrics (Cold Wave):")
    for var, m in metrics.items():
        print(f"  {var}: Baseline MAE={m['baseline_MAE']:.2f} → Corrected MAE={m['corrected_MAE']:.2f} "
              f"(improvement {(1 - m['corrected_MAE']/m['baseline_MAE'])*100:.1f}%)")


if __name__ == "__main__":
    main()
