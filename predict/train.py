"""
Unified Training Script for LSTM and TimeLLM on VPP Data.

Usage:
    uv run predict/train.py --model lstm          # Train LSTM only
    uv run predict/train.py --model timellm       # Train TimeLLM only
    uv run predict/train.py --model all           # Train both

    uv run predict/train.py --model lstm --epochs 80 --lookback 1440
    uv run predict/train.py --model timellm --epochs 50 --lr 0.005
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

_PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


def train_lstm(args):
    """Retrain LSTM Direct Multi-Step forecaster on VPP data."""
    import torch
    import pandas as pd
    from predict.lstm.lstm_model import (
        LSTMDirect, train_model, MODEL_DIR,
        _ensure_datetime, _resolve_target_column, _to_float_series,
        _resample_to_15min, infer_step_minutes,
    )
    from sklearn.preprocessing import MinMaxScaler
    import joblib
    import json

    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    df = _ensure_datetime(df, "2026-01-01")
    df = df.sort_values("Datetime").reset_index(drop=True)

    step_min = infer_step_minutes(df)
    if step_min < 15:
        df = _resample_to_15min(df)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[LSTM] Device: {device}")
    print(f"[LSTM] Data: {len(df)} rows (15-min) from {csv_path.name}")
    print(f"[LSTM] Config: lookback={args.lookback}, forecast_steps={args.forecast_steps}, "
          f"hidden={args.hidden_size}, layers={args.num_layers}, epochs={args.epochs}, lr={args.lr}")

    targets = ["Load", "PV", "Price"]
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    for target_name in targets:
        col = _resolve_target_column(df, target_name)
        if not col:
            print(f"  [SKIP] No column found for target={target_name}")
            continue

        series = _to_float_series(df[col])
        series = series[np.isfinite(series)]
        if series.size < args.lookback + args.forecast_steps + 10:
            print(f"  [SKIP] Not enough data for {target_name}: {series.size} rows")
            continue

        print(f"\n  Training Direct Multi-Step LSTM for target={target_name} "
              f"(series length={series.size})...")
        t0 = time.time()

        scaler = MinMaxScaler()
        scaled = scaler.fit_transform(series.reshape(-1, 1)).reshape(-1)

        model = train_model(
            scaled,
            lookback=args.lookback,
            forecast_steps=args.forecast_steps,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device=device,
            max_train_samples=args.max_train_samples,
            early_stop_patience=args.patience,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
        )

        elapsed = time.time() - t0
        print(f"  Done in {elapsed:.1f}s")

        model_path = MODEL_DIR / f"lstm_{target_name}.pt"
        scaler_path = MODEL_DIR / f"scaler_{target_name}.pkl"
        config_path = MODEL_DIR / f"config_{target_name}.json"

        torch.save(model.state_dict(), model_path)
        joblib.dump(scaler, scaler_path)
        config_path.write_text(json.dumps({
            "lookback": args.lookback,
            "forecast_steps": args.forecast_steps,
            "hidden_size": args.hidden_size,
            "num_layers": args.num_layers,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "max_train_samples": args.max_train_samples,
            "early_stop_patience": args.patience,
        }, indent=2), encoding="utf-8")
        print(f"  Saved: {model_path}")

    print("\n[LSTM] All targets trained.")


def train_timellm_cmd(args):
    """Retrain TimeLLM on VPP data."""
    import torch
    from predict.timellm.timellm_model import TimeLLMConfig, train_timellm

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[TimeLLM] Device: {device}")

    cfg = TimeLLMConfig(
        seq_len=args.seq_len,
        pred_len=args.pred_len,
        label_len=args.label_len,
        enc_in=3,
        d_model=args.d_model,
        d_ff=args.d_ff,
        n_heads=8,
        llm_model="LLAMA",
        llm_dim=4096,
        llm_layers=args.llm_layers,
        dropout=0.1,
        patch_len=16,
        stride=8,
    )

    train_timellm(
        csv_path=args.csv,
        cfg=cfg,
        train_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        patience=args.patience,
        pct_start=args.pct_start,
        lradj=args.lradj,
        device=device,
    )


def main():
    parser = argparse.ArgumentParser(description="Train LSTM / TimeLLM on VPP data")
    parser.add_argument("--model", type=str, choices=["lstm", "timellm", "all"],
                        default="all", help="Which model to train")
    parser.add_argument("--csv", type=str,
                        default=str(Path(_PROJECT_ROOT) / "data" / "vpp_24h15min_data.csv"))
    parser.add_argument("--epochs", type=int, default=None,
                        help="Training epochs (default: 50 for LSTM, 30 for TimeLLM)")
    parser.add_argument("--lr", type=float, default=None,
                        help="Learning rate (default: 5e-4 for LSTM, 0.01 for TimeLLM)")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None,
                        help="Early stopping patience (default: 8 for LSTM, 5 for TimeLLM)")

    # LSTM-specific
    parser.add_argument("--lookback", type=int, default=192,
                        help="LSTM lookback window in 15-min steps (192 = 48h)")
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--max-train-samples", type=int, default=40000)
    parser.add_argument("--forecast-steps", type=int, default=48,
                        help="LSTM multi-step output length (48 = 12h at 15min)")

    # TimeLLM-specific
    parser.add_argument("--seq-len", type=int, default=192,
                        help="TimeLLM input length in 15-min steps (192 = 48h)")
    parser.add_argument("--pred-len", type=int, default=48)
    parser.add_argument("--label-len", type=int, default=48)
    parser.add_argument("--d-model", type=int, default=32)
    parser.add_argument("--d-ff", type=int, default=128)
    parser.add_argument("--llm-layers", type=int, default=6)
    parser.add_argument("--lradj", type=str, default="type1",
                        choices=["type1", "COS"],
                        help="LR schedule: type1=OneCycleLR (default), COS=CosineAnnealingLR")
    parser.add_argument("--pct-start", type=float, default=0.2,
                        help="OneCycleLR warmup fraction (default: 0.2)")

    args = parser.parse_args()

    if args.model in ("lstm", "all"):
        lstm_args = argparse.Namespace(
            csv=args.csv,
            epochs=args.epochs or 200,
            lr=args.lr or 5e-4,
            batch_size=args.batch_size or 128,
            patience=args.patience or 20,
            lookback=args.lookback,
            forecast_steps=args.forecast_steps,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            max_train_samples=args.max_train_samples,
        )
        train_lstm(lstm_args)

    if args.model in ("timellm", "all"):
        timellm_args = argparse.Namespace(
            csv=args.csv,
            epochs=args.epochs or 100,
            lr=args.lr or 0.01,
            batch_size=args.batch_size or 24,
            patience=args.patience or 10,
            seq_len=args.seq_len,
            pred_len=args.pred_len,
            label_len=args.label_len,
            d_model=args.d_model,
            d_ff=args.d_ff,
            llm_layers=args.llm_layers,
            lradj=args.lradj,
            pct_start=args.pct_start,
        )
        train_timellm_cmd(timellm_args)

    print("\nTraining complete!")


if __name__ == "__main__":
    main()
