import argparse
import json
import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

import joblib
import torch
from sklearn.preprocessing import MinMaxScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CSV = ROOT_DIR / "data" / "vpp_24h15min_data.csv"
MODEL_DIR = Path(__file__).resolve().parent / "checkpoints"
OUTPUT_DIR = ROOT_DIR / "data" / "output"

FORECAST_STEPS = 48

TARGET_COLUMN_CANDIDATES = {
    "Load": ["Load_MW", "Load_kW"],
    "PV": ["PV_MW", "PV_kW"],
    "Price": ["Price_CNY_kWh", "Price_CNY/kWh"],
}


class LSTMDirect(nn.Module):
    """LSTM encoder with direct multi-step output (all steps predicted at once)."""

    def __init__(self, input_size=1, hidden_size=128, num_layers=2,
                 dropout=0.1, forecast_steps=48):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.forecast_steps = forecast_steps

        self.encoder = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, forecast_steps),
        )

    def forward(self, x, target=None, teacher_forcing_ratio=0.0):
        output, (h, c) = self.encoder(x)
        last_output = output[:, -1, :]  # (batch, hidden_size)
        preds = self.head(last_output)  # (batch, forecast_steps)
        return preds.unsqueeze(-1)  # (batch, forecast_steps, 1)


# Keep alias for backwards compatibility with old checkpoints
LSTMSeq2Seq = LSTMDirect


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)


def make_multi_step_sequences(series: np.ndarray, lookback: int, forecast_steps: int):
    xs, ys = [], []
    for i in range(len(series) - lookback - forecast_steps + 1):
        xs.append(series[i: i + lookback])
        ys.append(series[i + lookback: i + lookback + forecast_steps])
    x = np.array(xs, dtype=np.float32)
    y = np.array(ys, dtype=np.float32)
    return x, y


def train_model(
    series: np.ndarray,
    lookback: int,
    forecast_steps: int,
    epochs: int,
    batch_size: int,
    lr: float,
    device,
    max_train_samples: int,
    early_stop_patience: int,
    hidden_size: int = 128,
    num_layers: int = 2,
):
    x, y = make_multi_step_sequences(series, lookback, forecast_steps)
    if max_train_samples > 0 and len(x) > max_train_samples:
        x = x[-max_train_samples:]
        y = y[-max_train_samples:]

    x_tensor = torch.from_numpy(x).unsqueeze(-1)  # (N, lookback, 1)
    y_tensor = torch.from_numpy(y).unsqueeze(-1)  # (N, forecast_steps, 1)

    dataset = TensorDataset(x_tensor, y_tensor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = LSTMDirect(
        hidden_size=hidden_size,
        num_layers=num_layers,
        forecast_steps=forecast_steps,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    from tqdm import tqdm

    model.train()
    best_epoch_loss = float("inf")
    stale_epochs = 0
    pbar = tqdm(range(epochs), desc="LSTM Direct Multi-Step Training", unit="epoch")

    for epoch in pbar:
        epoch_loss_sum = 0.0
        epoch_items = 0
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            preds = model(batch_x)
            loss = loss_fn(preds, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            batch_n = int(batch_x.shape[0])
            epoch_loss_sum += float(loss.item()) * batch_n
            epoch_items += batch_n

        epoch_loss = epoch_loss_sum / max(1, epoch_items)
        pbar.set_postfix(loss=f"{epoch_loss:.6f}", best=f"{best_epoch_loss:.6f}")
        if epoch_loss < (best_epoch_loss - 1e-6):
            best_epoch_loss = epoch_loss
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= early_stop_patience:
                pbar.close()
                break

    return model


def direct_forecast(model, last_window: np.ndarray, steps: int, device):
    """Single forward pass multi-step prediction."""
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(last_window).float().unsqueeze(0).unsqueeze(-1).to(device)
        preds = model(x, target=None, teacher_forcing_ratio=0.0)
        out = preds.squeeze(0).squeeze(-1).cpu().numpy()
    return out[:steps]


def load_or_train(
    target_name: str,
    series: np.ndarray,
    lookback: int,
    forecast_steps: int,
    epochs: int,
    batch_size: int,
    lr: float,
    device,
    retrain: bool,
    max_train_samples: int,
    early_stop_patience: int,
    hidden_size: int = 128,
    num_layers: int = 2,
):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / f"lstm_{target_name}.pt"
    scaler_path = MODEL_DIR / f"scaler_{target_name}.pkl"
    config_path = MODEL_DIR / f"config_{target_name}.json"

    if model_path.exists() and scaler_path.exists() and not retrain:
        cfg = {}
        if config_path.exists():
            cfg = json.loads(config_path.read_text())
        # Force retrain if old architecture (no forecast_steps in config)
        if "forecast_steps" not in cfg:
            print(f"  [INFO] Old checkpoint for {target_name} — retraining with Direct Multi-Step...")
            retrain = True
        else:
            trained_lookback = cfg.get("lookback", lookback)
            trained_fs = cfg.get("forecast_steps", forecast_steps)
            hs = cfg.get("hidden_size", hidden_size)
            nl = cfg.get("num_layers", num_layers)
            model = LSTMDirect(
                hidden_size=hs, num_layers=nl, forecast_steps=trained_fs
            ).to(device)
            state = torch.load(model_path, map_location=device, weights_only=True)
            model.load_state_dict(state)
            scaler = joblib.load(scaler_path)
            return model, scaler, trained_lookback

    print(f"  Training Direct Multi-Step LSTM for target={target_name}, lookback={lookback}, "
          f"forecast_steps={forecast_steps}, hidden={hidden_size}, epochs={epochs}...")
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(series.reshape(-1, 1)).reshape(-1)
    model = train_model(
        scaled,
        lookback,
        forecast_steps,
        epochs,
        batch_size,
        lr,
        device,
        max_train_samples=max_train_samples,
        early_stop_patience=early_stop_patience,
        hidden_size=hidden_size,
        num_layers=num_layers,
    )
    torch.save(model.state_dict(), model_path)
    joblib.dump(scaler, scaler_path)
    config_path.write_text(
        json.dumps(
            {
                "lookback": lookback,
                "forecast_steps": forecast_steps,
                "hidden_size": hidden_size,
                "num_layers": num_layers,
                "epochs": epochs,
                "batch_size": batch_size,
                "lr": lr,
                "max_train_samples": max_train_samples,
                "early_stop_patience": early_stop_patience,
            },
            ensure_ascii=True,
            indent=2,
        ),
        encoding="utf-8",
    )
    return model, scaler, lookback


def _resolve_target_column(df: pd.DataFrame, target_name: str) -> str:
    candidates = TARGET_COLUMN_CANDIDATES.get(target_name) or []
    for c in candidates:
        if c in df.columns:
            return c
    return ""


def _to_float_series(series: pd.Series) -> np.ndarray:
    values = pd.to_numeric(series, errors="coerce").astype(float).values
    return values


def baseline_forecast(series: np.ndarray, steps: int) -> np.ndarray:
    series = np.asarray(series, dtype=np.float32)
    if series.size == 0:
        return np.zeros(steps, dtype=np.float32)
    if series.size >= steps:
        return series[-steps:].astype(np.float32)
    reps = int(np.ceil(steps / series.size))
    tiled = np.tile(series, reps)[:steps]
    return tiled.astype(np.float32)


def forecast_target(
    df: pd.DataFrame,
    target_name: str,
    lookback: int,
    steps: int,
    args,
    *,
    strict_ml: bool = False,
) -> np.ndarray:
    col = _resolve_target_column(df, target_name)
    if not col:
        if strict_ml:
            raise ValueError(f"missing column for target={target_name}")
        return np.zeros(steps, dtype=np.float32)

    series = _to_float_series(df[col])
    series = series[np.isfinite(series)]
    if series.size == 0:
        if strict_ml:
            raise ValueError(f"empty series for target={target_name}")
        return np.zeros(steps, dtype=np.float32)

    forecast_steps = getattr(args, "forecast_steps", FORECAST_STEPS)
    safe_lookback = int(min(max(4, lookback), max(4, series.size - forecast_steps - 1)))
    if series.size < (safe_lookback + forecast_steps + 4):
        if strict_ml:
            raise ValueError(f"not enough history for LSTM: size={series.size}")
        return baseline_forecast(series, steps)

    model, scaler, trained_lookback = load_or_train(
        target_name=target_name,
        series=series,
        lookback=safe_lookback,
        forecast_steps=forecast_steps,
        epochs=getattr(args, "epochs", 200),
        batch_size=getattr(args, "batch_size", 128),
        lr=getattr(args, "lr", 5e-4),
        device=args.device,
        retrain=getattr(args, "retrain", False),
        max_train_samples=getattr(args, "max_train_samples", 40000),
        early_stop_patience=getattr(args, "early_stop_patience", 20),
        hidden_size=getattr(args, "hidden_size", 128),
        num_layers=getattr(args, "num_layers", 2),
    )
    if trained_lookback is not None:
        safe_lookback = min(trained_lookback, series.size - 1)
    scaled = scaler.transform(series.reshape(-1, 1)).reshape(-1)
    last_window = scaled[-safe_lookback:]
    preds_scaled = direct_forecast(model, last_window, steps, args.device)
    preds = scaler.inverse_transform(preds_scaled.reshape(-1, 1)).reshape(-1)
    return preds.astype(np.float32)


def forecast_recent_window(
    *,
    csv_path: str,
    targets: List[str],
    window_rows: int,
    steps: int = 48,
    lookback: int = 192,
    retrain: bool = False,
    base_date: str = "2026-01-01",
) -> Dict[str, np.ndarray]:
    """
    Load CSV, resample to 15-min intervals, and forecast `steps` ahead for each target.
    Default lookback=192 (= 48h at 15-min resolution), steps=48 (= 12h).
    """
    p = Path(csv_path)
    if not p.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(p, encoding="utf-8-sig")
    df = _ensure_datetime(df, base_date)
    df = df.sort_values("Datetime").reset_index(drop=True)

    step_min = infer_step_minutes(df)
    if step_min < 15:
        df = _resample_to_15min(df)

    if window_rows > 0 and len(df) > window_rows:
        df = df.iloc[-window_rows:].reset_index(drop=True)

    class _Args:
        pass

    args = _Args()
    args.epochs = 200
    args.batch_size = 128
    args.lr = 5e-4
    args.retrain = retrain
    args.max_train_samples = 40000
    args.early_stop_patience = 20
    args.hidden_size = 128
    args.num_layers = 2
    args.forecast_steps = FORECAST_STEPS
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    outputs: Dict[str, np.ndarray] = {}
    for t in targets:
        outputs[t] = forecast_target(df, t, lookback, steps, args, strict_ml=True)
    return outputs


def build_future_index(df: pd.DataFrame, steps: int):
    dt = pd.to_datetime(df["Datetime"])
    dt = dt.dropna()
    if dt.empty:
        base = pd.Timestamp.today().normalize()
        return pd.date_range(base, periods=steps, freq="15min")

    dt = dt.sort_values()
    last_time = dt.iloc[-1]

    freq = pd.infer_freq(dt)
    if freq is None:
        diffs = dt.diff().dropna().dt.total_seconds().values
        if diffs.size:
            median_s = float(np.median(diffs))
            freq = f"{int(max(1, round(median_s / 60.0)))}min"
        else:
            freq = "15min"

    offset = pd.tseries.frequencies.to_offset(freq)
    future_index = pd.date_range(last_time + offset, periods=steps, freq=freq)
    return future_index


def _resample_to_15min(df: pd.DataFrame) -> pd.DataFrame:
    num_cols = [c for c in ["PV_kW", "Load_kW", "Price_CNY_kWh",
                            "PV_MW", "Load_MW", "Price_CNY/kWh"] if c in df.columns]
    resampled = (
        df.set_index("Datetime")[num_cols]
        .resample("15min")
        .mean()
        .dropna()
        .reset_index()
    )
    return resampled


def infer_step_minutes(df: pd.DataFrame) -> int:
    dt = pd.to_datetime(df["Datetime"], errors="coerce").dropna().sort_values()
    if dt.size < 2:
        return 1
    diffs = dt.diff().dropna().dt.total_seconds().values
    if diffs.size == 0:
        return 1
    median_s = float(np.median(diffs))
    return int(max(1, round(median_s / 60.0)))


def _ensure_datetime(df: pd.DataFrame, base_date: str) -> pd.DataFrame:
    if "Datetime" in df.columns:
        df["Datetime"] = pd.to_datetime(df["Datetime"], errors="coerce")
        return df
    if "Hour" in df.columns:
        base = pd.Timestamp(base_date)
        hours = pd.to_numeric(df["Hour"], errors="coerce").astype(float)
        df["Datetime"] = base + pd.to_timedelta(hours, unit="h")
        return df
    raise ValueError("CSV must include 'Datetime' or 'Hour' column.")


def main():
    parser = argparse.ArgumentParser(description="Train or load LSTM Direct Multi-Step and forecast 12h.")
    parser.add_argument("--csv", type=str, default=str(DEFAULT_CSV))
    parser.add_argument("--lookback", type=int, default=192, help="lookback in 15-min steps; 192 = 48h")
    parser.add_argument("--steps", type=int, default=48, help="forecast horizon in 15-min steps; 48 = 12h")
    parser.add_argument("--forecast-steps", type=int, default=48, help="model output length")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--max-train-samples", type=int, default=40000)
    parser.add_argument("--early-stop-patience", type=int, default=20)
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--base-date", type=str, default="2026-01-01")
    args = parser.parse_args()

    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.hidden_size = 128
    args.num_layers = 2

    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    df = _ensure_datetime(df, args.base_date)
    df = df.sort_values("Datetime").reset_index(drop=True)

    step_minutes = infer_step_minutes(df)
    if step_minutes < 15:
        df = _resample_to_15min(df)

    forecast_steps = args.forecast_steps

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    future_index = build_future_index(df, forecast_steps)

    for target in ["Load", "PV", "Price"]:
        preds = forecast_target(df, target, args.lookback, forecast_steps, args)
        output_df = pd.DataFrame(
            {
                "Datetime": future_index,
                f"{target}_Forecast": preds,
            }
        )
        output_path = OUTPUT_DIR / f"{target}_forecast_12h.csv"
        output_df.to_csv(output_path, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    set_seed(42)
    main()
