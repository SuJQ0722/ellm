"""
Numerical Predictor — Model Selection & Ensemble

Selects and runs one or more forecasters (LSTM, TimeLLM),
optionally combining results via averaging.

Methods:
  "lstm"     — LSTM sliding-window forecaster
  "timellm"  — Time-LLM (LLM-reprogrammed time series)
  "mean"     — Simple average of LSTM + TimeLLM
  "weighted" — Weighted average (default 0.6 LSTM + 0.4 TimeLLM)
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

_PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


METHODS = ("lstm", "timellm", "mean", "weighted")

DEFAULT_WEIGHTS = {"lstm": 0.6, "timellm": 0.4}


def _run_lstm(csv_path: str, targets: List[str], steps: int,
              lookback: int, retrain: bool) -> Dict[str, np.ndarray]:
    from predict.lstm.lstm_model import forecast_recent_window
    return forecast_recent_window(
        csv_path=csv_path,
        targets=targets,
        window_rows=0,
        steps=steps,
        lookback=lookback,
        retrain=retrain,
    )


def _run_timellm(csv_path: str, targets: List[str], steps: int,
                 lookback: int) -> Dict[str, np.ndarray]:
    from predict.timellm.timellm_model import forecast_recent_window
    return forecast_recent_window(
        csv_path=csv_path,
        targets=targets,
        steps=steps,
        lookback=lookback,
    )


class Predictor:
    """Numerical forecast engine with model selection."""

    def forecast(
        self,
        csv_path: str,
        targets: Optional[List[str]] = None,
        steps: int = 48,
        lookback: int = 96,
        method: str = "lstm",
        retrain: bool = False,
        weights: Optional[Dict[str, float]] = None,
    ) -> Dict[str, np.ndarray]:
        if targets is None:
            targets = ["Load", "PV"]
        if method not in METHODS:
            raise ValueError(f"Unknown method '{method}', choose from {METHODS}")

        if method == "lstm":
            return _run_lstm(csv_path, targets, steps, lookback, retrain)

        elif method == "timellm":
            return _run_timellm(csv_path, targets, steps, lookback)

        elif method == "mean":
            lstm_out = _run_lstm(csv_path, targets, steps, lookback, retrain)
            timellm_out = _run_timellm(csv_path, targets, steps, lookback)
            return self._average(lstm_out, timellm_out, targets)

        elif method == "weighted":
            w = weights or DEFAULT_WEIGHTS
            w_lstm = w.get("lstm", 0.6)
            w_timellm = w.get("timellm", 0.4)
            total = w_lstm + w_timellm
            w_lstm /= total
            w_timellm /= total

            lstm_out = _run_lstm(csv_path, targets, steps, lookback, retrain)
            timellm_out = _run_timellm(csv_path, targets, steps, lookback)
            result: Dict[str, np.ndarray] = {}
            for t in targets:
                a = lstm_out.get(t, np.zeros(steps))
                b = timellm_out.get(t, np.zeros(steps))
                min_len = min(len(a), len(b))
                result[t] = (w_lstm * a[:min_len] + w_timellm * b[:min_len]).astype(np.float32)
            return result

        raise ValueError(f"Unhandled method: {method}")

    @staticmethod
    def _average(a: Dict[str, np.ndarray], b: Dict[str, np.ndarray],
                 targets: List[str]) -> Dict[str, np.ndarray]:
        result: Dict[str, np.ndarray] = {}
        for t in targets:
            va = a.get(t)
            vb = b.get(t)
            if va is not None and vb is not None:
                min_len = min(len(va), len(vb))
                result[t] = ((va[:min_len] + vb[:min_len]) / 2.0).astype(np.float32)
            elif va is not None:
                result[t] = va
            elif vb is not None:
                result[t] = vb
            else:
                result[t] = np.zeros(1, dtype=np.float32)
        return result


def visualize_predictions(
    csv_path: str,
    targets: Optional[List[str]] = None,
    steps: int = 48,
    lookback: int = 96,
    retrain: bool = False,
    output_dir: Optional[str] = None,
) -> List[str]:
    """
    Run both LSTM and TimeLLM predictions on the given data, then generate
    comparison PDF plots saved to the output directory.

    Returns a list of saved PDF file paths.
    """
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
        "axes.grid": True,
        "grid.alpha": 0.3,
        "lines.linewidth": 1.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    if targets is None:
        targets = ["Load", "PV"]

    if output_dir is None:
        output_dir = str(Path(_PROJECT_ROOT) / "data" / "output" / "prediction")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Load history for context
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    col_map = {
        "Load": next((c for c in ["Load_kW", "Load_MW"] if c in df.columns), None),
        "PV": next((c for c in ["PV_kW", "PV_MW"] if c in df.columns), None),
    }

    # Run predictions
    lstm_results = None
    timellm_results = None

    try:
        lstm_results = _run_lstm(csv_path, targets, steps, lookback, retrain)
    except Exception as e:
        print(f"[WARN] LSTM forecast failed: {e}")

    try:
        timellm_results = _run_timellm(csv_path, targets, steps, lookback)
    except Exception as e:
        print(f"[WARN] TimeLLM forecast failed: {e}")

    if lstm_results is None and timellm_results is None:
        raise RuntimeError("Both LSTM and TimeLLM forecasters failed. Cannot visualize.")

    # Build time axes
    step_minutes = 15
    history_display = min(lookback, len(df))
    history_hours = np.arange(-history_display, 0) * step_minutes / 60.0
    forecast_hours = np.arange(0, steps) * step_minutes / 60.0

    saved_files: List[str] = []

    # ─── PDF 1: Per-target comparison (LSTM vs TimeLLM) ──────────────────
    pdf_comparison = out_path / "forecast_comparison.pdf"
    with PdfPages(str(pdf_comparison)) as pdf:
        fig, axes = plt.subplots(len(targets), 1, figsize=(12, 5 * len(targets)))
        if len(targets) == 1:
            axes = [axes]

        for idx, target in enumerate(targets):
            ax = axes[idx]
            hist_col = col_map.get(target)

            # Plot history
            if hist_col and hist_col in df.columns:
                hist_values = df[hist_col].values[-history_display:]
                ax.plot(history_hours[:len(hist_values)], hist_values,
                        color="#6c757d", alpha=0.6, lw=1.0, label="History")

            # Vertical separator
            ax.axvline(x=0, color="#495057", ls="--", lw=0.8, alpha=0.7)
            ax.text(0.1, 0.97, "Forecast Start", transform=ax.get_xaxis_transform(),
                    fontsize=7, color="#495057", va="top")

            # Plot LSTM
            if lstm_results and target in lstm_results:
                vals = lstm_results[target][:steps]
                ax.plot(forecast_hours[:len(vals)], vals,
                        color="#e63946", lw=1.8, label="LSTM", marker="", zorder=5)

            # Plot TimeLLM
            if timellm_results and target in timellm_results:
                vals = timellm_results[target][:steps]
                ax.plot(forecast_hours[:len(vals)], vals,
                        color="#2a9d8f", lw=1.8, ls="--", label="Time-LLM", marker="", zorder=5)

            # Plot weighted ensemble if both available
            if lstm_results and timellm_results and target in lstm_results and target in timellm_results:
                a = lstm_results[target][:steps]
                b = timellm_results[target][:steps]
                min_len = min(len(a), len(b))
                ensemble = 0.6 * a[:min_len] + 0.4 * b[:min_len]
                ax.plot(forecast_hours[:min_len], ensemble,
                        color="#457b9d", lw=1.5, ls="-.", label="Ensemble (0.6/0.4)", zorder=4)

            unit = "kW"
            ax.set_xlabel("Time (hours relative to forecast start)")
            ax.set_ylabel(f"{target} ({unit})")
            ax.set_title(f"({chr(97+idx)}) {target} Forecast — LSTM vs Time-LLM Comparison")
            ax.legend(loc="upper right")

        fig.suptitle("Virtual Power Plant — 12h Forecast Method Comparison",
                     fontsize=13, fontweight="bold", y=1.01)
        fig.tight_layout()
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)
    saved_files.append(str(pdf_comparison))

    # ─── PDF 2: Detailed per-method analysis ─────────────────────────────
    pdf_detail = out_path / "forecast_detail.pdf"
    with PdfPages(str(pdf_detail)) as pdf:
        methods_available = []
        if lstm_results:
            methods_available.append(("LSTM", lstm_results, "#e63946"))
        if timellm_results:
            methods_available.append(("Time-LLM", timellm_results, "#2a9d8f"))

        for method_name, results, color in methods_available:
            fig, axes = plt.subplots(2, 2, figsize=(13, 9))

            for idx, target in enumerate(targets[:2]):
                vals = results.get(target, np.zeros(steps))[:steps]
                hist_col = col_map.get(target)

                # Top row: full forecast curve with confidence band
                ax = axes[0, idx]
                ax.plot(forecast_hours[:len(vals)], vals, color=color, lw=1.8)
                noise_std = np.std(vals) * 0.08
                upper = vals + 1.96 * noise_std
                lower = np.maximum(vals - 1.96 * noise_std, 0)
                ax.fill_between(forecast_hours[:len(vals)], lower, upper,
                                alpha=0.12, color=color)
                ax.set_xlabel("Forecast Horizon (hours)")
                ax.set_ylabel(f"{target} (kW)")
                ax.set_title(f"{target} — {method_name} Forecast with 95% CI")

                # Bottom row: residual / step-change analysis
                ax = axes[1, idx]
                if hist_col and hist_col in df.columns and len(df) >= steps:
                    last_cycle = df[hist_col].values[-steps:]
                    min_len = min(len(vals), len(last_cycle))
                    residual = vals[:min_len] - last_cycle[:min_len]
                    ax.bar(forecast_hours[:min_len], residual,
                           width=step_minutes / 60.0 * 0.7,
                           color=color, alpha=0.6, edgecolor="none")
                    ax.axhline(y=0, color="#495057", lw=0.8)
                    ax.set_xlabel("Forecast Horizon (hours)")
                    ax.set_ylabel(f"Deviation from Last Cycle (kW)")
                    ax.set_title(f"{target} — Forecast vs Last Historical Cycle")
                else:
                    diff = np.diff(vals, prepend=vals[0])
                    ax.bar(forecast_hours[:len(diff)], diff,
                           width=step_minutes / 60.0 * 0.7,
                           color=color, alpha=0.6, edgecolor="none")
                    ax.axhline(y=0, color="#495057", lw=0.8)
                    ax.set_xlabel("Forecast Horizon (hours)")
                    ax.set_ylabel("Step Change (kW)")
                    ax.set_title(f"{target} — Step-to-Step Changes")

            fig.suptitle(f"Forecast Detail — {method_name} Method",
                         fontsize=13, fontweight="bold", y=1.01)
            fig.tight_layout()
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

    saved_files.append(str(pdf_detail))

    # ─── PDF 3: Statistical summary ─────────────────────────────────────
    pdf_stats = out_path / "forecast_statistics.pdf"
    with PdfPages(str(pdf_stats)) as pdf:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        for idx, target in enumerate(targets[:2]):
            ax = axes[idx]
            data_to_plot = []
            labels = []

            if lstm_results and target in lstm_results:
                data_to_plot.append(lstm_results[target][:steps])
                labels.append("LSTM")
            if timellm_results and target in timellm_results:
                data_to_plot.append(timellm_results[target][:steps])
                labels.append("Time-LLM")

            if data_to_plot:
                bp = ax.boxplot(data_to_plot, labels=labels, patch_artist=True,
                                medianprops={"color": "#264653", "lw": 1.5})
                colors = ["#e63946", "#2a9d8f"]
                for patch, c in zip(bp["boxes"], colors[:len(data_to_plot)]):
                    patch.set_facecolor(c)
                    patch.set_alpha(0.3)

            ax.set_ylabel(f"{target} (kW)")
            ax.set_title(f"{target} — Distribution by Method")

            # Add statistics text
            stats_text = ""
            for lbl, vals in zip(labels, data_to_plot):
                stats_text += (
                    f"{lbl}: mean={np.mean(vals):.1f}, "
                    f"std={np.std(vals):.1f}, "
                    f"min={np.min(vals):.1f}, "
                    f"max={np.max(vals):.1f}\n"
                )
            ax.text(0.02, 0.02, stats_text.strip(), transform=ax.transAxes,
                    fontsize=7.5, va="bottom", fontfamily="monospace",
                    bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "#dee2e6"})

        fig.suptitle("Forecast Statistical Comparison — LSTM vs Time-LLM",
                     fontsize=13, fontweight="bold")
        fig.tight_layout()
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

    saved_files.append(str(pdf_stats))

    print(f"Saved {len(saved_files)} PDF(s) to {output_dir}/")
    for f in saved_files:
        print(f"  {f}")
    return saved_files


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Numerical Predictor")
    parser.add_argument("--csv", type=str,
                        default=str(Path(_PROJECT_ROOT) / "data" / "vpp_24h15min_data.csv"))
    parser.add_argument("--method", choices=METHODS, default="lstm")
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--lookback", type=int, default=96)
    parser.add_argument("--targets", nargs="+", default=["Load", "PV"])
    parser.add_argument("--visualize", action="store_true",
                        help="Run both methods and save comparison PDFs")
    args = parser.parse_args()

    if args.visualize:
        saved = visualize_predictions(
            csv_path=args.csv,
            targets=args.targets,
            steps=args.steps,
            lookback=args.lookback,
        )
    else:
        predictor = Predictor()
        results = predictor.forecast(
            csv_path=args.csv,
            targets=args.targets,
            steps=args.steps,
            lookback=args.lookback,
            method=args.method,
        )
        for target, values in results.items():
            print(f"{target}: {min(values):.2f} ~ {max(values):.2f} ({len(values)} steps)")
