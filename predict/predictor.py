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
                 lookback: int, original_csv: str = "",
                 window_rows: int = 0) -> Dict[str, np.ndarray]:
    from predict.timellm.timellm_model import forecast_recent_window
    use_csv = original_csv if original_csv else csv_path
    return forecast_recent_window(
        csv_path=use_csv,
        targets=targets,
        steps=steps,
        lookback=lookback,
        window_rows=window_rows,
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
    lookback: int = 96,
    retrain: bool = False,
    output_dir: Optional[str] = None,
    method: str = "all",
) -> List[str]:
    """
    Hold out the last `steps` rows as GT, predict from the preceding data,
    then plot forecast vs GT on the same time axis.

    method: "lstm", "timellm", or "all" (both).
    Layout: rows = [1h, 4h, 24h], cols = [Load, PV, Price]
    """
    import tempfile
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral"],
        "font.sans-serif": ["STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "legend.fontsize": 7.5,
        "legend.framealpha": 0.9,
        "axes.grid": False,
        "lines.linewidth": 1.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    if targets is None:
        targets = ["Load", "PV", "Price"]

    if output_dir is None:
        output_dir = str(Path(_PROJECT_ROOT) / "data" / "output" / "prediction")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    run_lstm = method in ("lstm", "all")
    run_timellm = method in ("timellm", "all")

    df = pd.read_csv(csv_path, encoding="utf-8-sig")

    # Resample to 15-min FIRST so holdout and predictions share the same resolution
    if "Datetime" not in df.columns and "Hour" in df.columns:
        import pandas as _pd
        base = _pd.Timestamp("2026-01-01")
        hours = pd.to_numeric(df["Hour"], errors="coerce").astype(float)
        df["Datetime"] = base + pd.to_timedelta(hours, unit="h")
    else:
        df["Datetime"] = pd.to_datetime(df["Datetime"], errors="coerce")
    df = df.sort_values("Datetime").reset_index(drop=True)

    dt = df["Datetime"].dropna()
    if dt.size >= 2:
        median_s = float(dt.diff().dropna().dt.total_seconds().median())
        if median_s < 15 * 60:
            num_cols = [c for c in ["PV_kW", "Load_kW", "Price_CNY_kWh",
                                    "PV_MW", "Load_MW", "Price_CNY/kWh"] if c in df.columns]
            df = (
                df.set_index("Datetime")[num_cols]
                .resample("15min")
                .mean()
                .dropna()
                .reset_index()
            )

    col_map = {
        "Load": next((c for c in ["Load_kW", "Load_MW"] if c in df.columns), None),
        "PV": next((c for c in ["PV_kW", "PV_MW"] if c in df.columns), None),
        "Price": next((c for c in ["Price_CNY_kWh", "Price_CNY/kWh"] if c in df.columns), None),
    }

    ylabel_map = {
        "Load": "Power (kW)",
        "PV": "Power (kW)",
        "Price": "Price (CNY/kWh)",
    }

    horizons = [
        ("1h", 4),
        ("4h", 16),
        ("12h", 48),
    ]
    max_steps = 48

    n_cols = len(targets)
    fig, axes = plt.subplots(3, n_cols, figsize=(4.5 * n_cols, 10))

    if len(df) <= max_steps + lookback:
        print(f"[WARN] Not enough data for holdout")
        return []

    # Always hold out the last 48 15-min steps; predict once
    hist_len = min(max_steps, lookback)

    df_input = df.iloc[:-max_steps]
    df_holdout = df.iloc[-max_steps:]

    tmp_file = tempfile.NamedTemporaryFile(
        suffix=".csv", delete=False, mode="w", encoding="utf-8-sig")
    df_input.to_csv(tmp_file, index=False)
    tmp_file.close()
    tmp_csv = tmp_file.name

    lstm_results = None
    timellm_results = None

    if run_lstm:
        try:
            lstm_results = _run_lstm(tmp_csv, targets, max_steps, lookback, retrain)
        except Exception as e:
            print(f"[WARN] LSTM forecast failed: {e}")

    if run_timellm:
        try:
            timellm_results = _run_timellm(tmp_csv, targets, max_steps, lookback)
        except Exception as e:
            print(f"[WARN] TimeLLM forecast failed: {e}")

    import os
    os.unlink(tmp_csv)

    for row_idx, (horizon_label, steps) in enumerate(horizons):
        for col_idx, target in enumerate(targets):
            ax = axes[row_idx, col_idx]
            hist_col = col_map.get(target)

            if hist_col and hist_col in df_input.columns:
                anchor = df_input[hist_col].values[-1]

                # History: ends at x=0 (anchor point)
                show_hist = min(steps, hist_len)
                hist_vals = df_input[hist_col].values[-show_hist:]
                hist_x = np.arange(-show_hist + 1, 1)
                ax.plot(hist_x, hist_vals,
                        color="#BBBBBB", lw=0.7, label="History")

                # GT: subdued style
                if hist_col in df_holdout.columns:
                    gt = np.concatenate([[anchor],
                                         df_holdout[hist_col].values[:steps]])
                    gt_x = np.arange(0, len(gt))
                    ax.plot(gt_x, gt,
                            color="#888888", lw=1.0, ls="-", label="Ground Truth")

                # LSTM: bold red
                if lstm_results and target in lstm_results:
                    vals = np.concatenate([[anchor],
                                           lstm_results[target][:steps]])
                    ax.plot(np.arange(0, len(vals)), vals,
                            color="#D62728", lw=1.6, ls="-", label="LSTM")

                # TimeLLM: bold blue
                if timellm_results and target in timellm_results:
                    vals = np.concatenate([[anchor],
                                           timellm_results[target][:steps]])
                    ax.plot(np.arange(0, len(vals)), vals,
                            color="#1F77B4", lw=1.6, ls="--", label="Time-LLM")

            ax.axvline(0, color="#AAAAAA", lw=0.6, ls=":")
            ax.set_xlabel("Time Step (15min)")
            ax.set_ylabel(ylabel_map.get(target, "Value"))
            ax.set_title(f"{target} — {horizon_label}")
            ax.legend(loc="upper left")

    fig.suptitle("Prediction Comparison — LSTM vs Time-LLM",
                 fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])

    saved_files: List[str] = []

    pdf_path = out_path / f"prediction_comparison_{method}.pdf"
    with PdfPages(str(pdf_path)) as pdf:
        pdf.savefig(fig, bbox_inches="tight")
    saved_files.append(str(pdf_path))

    png_path = out_path / f"prediction_comparison_{method}.png"
    fig.savefig(str(png_path), dpi=200, bbox_inches="tight")
    saved_files.append(str(png_path))

    plt.close(fig)

    print(f"Saved {len(saved_files)} file(s) to {output_dir}/")
    for f in saved_files:
        print(f"  {f}")
    return saved_files


if __name__ == "__main__":
    import argparse

    VIS_METHODS = ("lstm", "timellm", "all")

    parser = argparse.ArgumentParser(description="Numerical Predictor")
    parser.add_argument("--csv", type=str,
                        default=str(Path(_PROJECT_ROOT) / "data" / "vpp_24h15min_data.csv"))
    parser.add_argument("--method", choices=list(METHODS) + ["all"], default="lstm",
                        help="Prediction method (lstm/timellm/mean/weighted for forecast; "
                             "lstm/timellm/all for --visualize)")
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--lookback", type=int, default=96)
    parser.add_argument("--targets", nargs="+", default=["Load", "PV", "Price"])
    parser.add_argument("--visualize", action="store_true",
                        help="Generate comparison plots (use --method to select model)")
    args = parser.parse_args()

    if args.visualize:
        vis_method = args.method if args.method in ("lstm", "timellm", "all") else "all"
        saved = visualize_predictions(
            csv_path=args.csv,
            targets=args.targets,
            lookback=args.lookback,
            method=vis_method,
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
