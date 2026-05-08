"""
Chapter 3 Experiment: Multi-horizon Prediction Comparison (LSTM vs TimeLLM)

Evaluates LSTM and TimeLLM on the same holdout set across 1h/4h/12h horizons.
Produces MAE/MSE metrics and a time-weighted ensemble.

Output: data/output/chap3/
"""

import sys
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

_PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

OUTPUT_DIR = Path(_PROJECT_ROOT) / "data" / "output" / "chap3"
CSV_PATH = Path(_PROJECT_ROOT) / "data" / "vpp_24h15min_data.csv"

HORIZONS = {"1h": 4, "4h": 16, "12h": 48}
TARGETS = ["Load", "PV", "Price"]
COL_MAP = {"Load": "Load_kW", "PV": "PV_kW", "Price": "Price_CNY_kWh"}


def load_and_resample():
    df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df = df.sort_values("Datetime").reset_index(drop=True)
    num_cols = ["PV_kW", "Load_kW", "Price_CNY_kWh"]
    df = (
        df.set_index("Datetime")[num_cols]
        .resample("15min")
        .mean()
        .dropna()
        .reset_index()
    )
    return df


def compute_metrics(gt: np.ndarray, pred: np.ndarray):
    mae = float(np.mean(np.abs(gt - pred)))
    mse = float(np.mean((gt - pred) ** 2))
    rmse = float(np.sqrt(mse))
    gt_safe = np.where(np.abs(gt) < 1e-6, 1e-6, gt)
    mape = float(np.mean(np.abs((gt - pred) / gt_safe)) * 100)
    ss_res = np.sum((gt - pred) ** 2)
    ss_tot = np.sum((gt - np.mean(gt)) ** 2)
    r2 = float(1 - ss_res / (ss_tot + 1e-8))
    return {"MAE": round(mae, 4), "MSE": round(mse, 4), "RMSE": round(rmse, 4),
            "MAPE": round(mape, 2), "R2": round(r2, 4)}


def run_experiment():
    print("=" * 70)
    print("  Chapter 3 Experiment: LSTM vs TimeLLM Multi-Horizon Comparison")
    print("=" * 70)

    df = load_and_resample()
    max_steps = 48

    df_input = df.iloc[:-max_steps]
    df_holdout = df.iloc[-max_steps:]

    tmp = tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w", encoding="utf-8-sig")
    df_input.to_csv(tmp, index=False)
    tmp.close()
    tmp_csv = tmp.name

    # Run LSTM
    print("\n[1/3] Running LSTM forecast...")
    from predict.lstm.lstm_model import forecast_recent_window as lstm_forecast
    lstm_results = lstm_forecast(
        csv_path=tmp_csv, targets=TARGETS, window_rows=0, steps=max_steps, lookback=192
    )

    # Run TimeLLM
    print("[2/3] Running TimeLLM forecast...")
    from predict.timellm.timellm_model import forecast_recent_window as timellm_forecast
    timellm_results = timellm_forecast(
        csv_path=tmp_csv, targets=TARGETS, steps=max_steps, lookback=192
    )

    import os
    os.unlink(tmp_csv)

    # Compute time-weighted ensemble
    # alpha_timellm(i) = 0.2 + 0.6 * (i / 47), alpha_lstm = 1 - alpha_timellm
    print("[3/3] Computing time-weighted ensemble...")
    steps_arr = np.arange(max_steps)
    alpha_timellm = 0.2 + 0.6 * (steps_arr / 47.0)
    alpha_lstm = 1.0 - alpha_timellm

    ensemble_results = {}
    for t in TARGETS:
        lstm_pred = lstm_results[t][:max_steps]
        timellm_pred = timellm_results[t][:max_steps]
        ensemble_results[t] = (alpha_lstm * lstm_pred + alpha_timellm * timellm_pred).astype(np.float32)

    # Evaluate
    results = {}
    for horizon_name, steps in HORIZONS.items():
        results[horizon_name] = {}
        for target in TARGETS:
            col = COL_MAP[target]
            gt = df_holdout[col].values[:steps].astype(np.float32)

            lstm_pred = lstm_results[target][:steps]
            timellm_pred = timellm_results[target][:steps]
            ens_pred = ensemble_results[target][:steps]

            results[horizon_name][target] = {
                "LSTM": compute_metrics(gt, lstm_pred),
                "TimeLLM": compute_metrics(gt, timellm_pred),
                "Weighted": compute_metrics(gt, ens_pred),
            }

    # Save results
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results_path = OUTPUT_DIR / "metrics.json"
    results_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n  Saved: {results_path}")

    # Print formatted table
    print("\n" + "=" * 70)
    print("  Results Table (MAE / MSE)")
    print("=" * 70)

    # Row 1: 1h + 4h (6 columns)
    h1_headers = []
    for h in ["1h", "4h"]:
        for t in TARGETS:
            h1_headers.append(f"{t}({h})")

    print(f"\n{'Model':<14} | " + " | ".join(f"{h:>12}" for h in h1_headers))
    print("-" * (16 + 15 * len(h1_headers)))

    for model in ["LSTM", "TimeLLM", "Weighted"]:
        mae_row = []
        mse_row = []
        for h in ["1h", "4h"]:
            for t in TARGETS:
                m = results[h][t][model]
                mae_row.append(f"{m['MAE']:>12.4f}")
                mse_row.append(f"{m['MSE']:>12.4f}")
        print(f"{model+' MAE':<14} | " + " | ".join(mae_row))
        print(f"{model+' MSE':<14} | " + " | ".join(mse_row))

    # Row 2: 12h (3 columns)
    print()
    h2_headers = [f"{t}(12h)" for t in TARGETS]
    print(f"{'Model':<14} | " + " | ".join(f"{h:>12}" for h in h2_headers))
    print("-" * (16 + 15 * len(h2_headers)))

    for model in ["LSTM", "TimeLLM", "Weighted"]:
        mae_row = []
        mse_row = []
        for t in TARGETS:
            m = results["12h"][t][model]
            mae_row.append(f"{m['MAE']:>12.4f}")
            mse_row.append(f"{m['MSE']:>12.4f}")
        print(f"{model+' MAE':<14} | " + " | ".join(mae_row))
        print(f"{model+' MSE':<14} | " + " | ".join(mse_row))

    # Save ensemble weights info
    weights_info = {
        "formula": "alpha_timellm(i) = 0.2 + 0.6 * (i / 47)",
        "1h_avg_alpha_timellm": round(float(alpha_timellm[:4].mean()), 3),
        "4h_avg_alpha_timellm": round(float(alpha_timellm[:16].mean()), 3),
        "12h_avg_alpha_timellm": round(float(alpha_timellm[:48].mean()), 3),
    }
    (OUTPUT_DIR / "ensemble_weights.json").write_text(
        json.dumps(weights_info, indent=2), encoding="utf-8"
    )

    # Save raw predictions
    preds = {
        "gt": {t: df_holdout[COL_MAP[t]].values.tolist() for t in TARGETS},
        "lstm": {t: lstm_results[t].tolist() for t in TARGETS},
        "timellm": {t: timellm_results[t].tolist() for t in TARGETS},
        "weighted": {t: ensemble_results[t].tolist() for t in TARGETS},
    }
    (OUTPUT_DIR / "predictions.json").write_text(
        json.dumps(preds, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"\n  All outputs saved to: {OUTPUT_DIR}/")
    print("=" * 70)
    return results


if __name__ == "__main__":
    run_experiment()
