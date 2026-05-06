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


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Numerical Predictor")
    parser.add_argument("--csv", type=str,
                        default=str(Path(_PROJECT_ROOT) / "data" / "vpp_24h15min_data.csv"))
    parser.add_argument("--method", choices=METHODS, default="lstm")
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--lookback", type=int, default=96)
    parser.add_argument("--targets", nargs="+", default=["Load", "PV"])
    args = parser.parse_args()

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
