"""
LSTM 推理 + 可视化
加载训练好的 LSTM 权重，在同一数据集上做推理，绘制 GT vs Prediction 曲线
"""
import sys
import os
import numpy as np
import pandas as pd
import torch
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.dates import DateFormatter
from pathlib import Path
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

# ========================== 模型定义 ==========================
class LSTMForecaster(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x):
        output, _ = self.lstm(x)
        last_step = output[:, -1, :]
        return self.head(last_step)


# ========================== 配置 ==========================
PROJECT_ROOT = Path("/mnt/afs_agents/sujiaqi/workspace/frontend")
MODEL_DIR = PROJECT_ROOT / "predict" / "models"
DATA_PATH = PROJECT_ROOT / "data" / "vpp_24h15min_data.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "output" / "lstm"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LOOKBACK = 96
TARGETS = {
    "Load": "Load_kW",
    "PV": "PV_kW",
    "Price": "Price_CNY_kWh",
}

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"设备: {device}")

# ========================== 加载数据 ==========================
print("\n[1/4] 加载数据...")
df = pd.read_csv(DATA_PATH, encoding='utf-8-sig')
df['Datetime'] = pd.to_datetime(df['Datetime'])
df = df.sort_values('Datetime').reset_index(drop=True)
print(f"  数据形状: {df.shape}")
print(f"  时间范围: {df['Datetime'].iloc[0]} ~ {df['Datetime'].iloc[-1]}")

# ========================== 加载模型 & 推理 ==========================
print("\n[2/4] 加载模型并推理...")

# 选取多个测试窗口进行评估
# 用数据后半部分作为测试区域
total_len = len(df)
test_start = total_len // 2  # 后半数据作为测试
test_len = total_len - test_start

# 每个 target 选若干窗口做滚动预测
PRED_STEPS = 96  # 预测 96 步 (与 Time-LLM pred_len 一致)
N_SAMPLES = 5

results = {}

for target_name, col_name in TARGETS.items():
    print(f"\n  --- {target_name} ({col_name}) ---")

    # 加载模型和 scaler
    model_path = MODEL_DIR / f"lstm_{target_name}.pt"
    scaler_path = MODEL_DIR / f"scaler_{target_name}.pkl"

    if not model_path.exists() or not scaler_path.exists():
        print(f"  跳过: 未找到权重 {model_path}")
        continue

    model = LSTMForecaster().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    scaler = joblib.load(scaler_path)
    print(f"  模型加载成功: {model_path}")

    # 提取原始序列
    series = pd.to_numeric(df[col_name], errors='coerce').astype(float).values
    series_scaled = scaler.transform(series.reshape(-1, 1)).reshape(-1)

    # 采样测试窗口
    max_start = total_len - LOOKBACK - PRED_STEPS
    sample_starts = np.linspace(test_start, max_start, N_SAMPLES, dtype=int)

    all_preds = []
    all_gts = []
    all_ts = []

    with torch.no_grad():
        for s_idx, start in enumerate(sample_starts):
            start = int(start)
            window = series_scaled[start:start + LOOKBACK].copy()
            gt = series[start + LOOKBACK:start + LOOKBACK + PRED_STEPS]

            # 滚动预测
            preds_scaled = []
            for step in range(PRED_STEPS):
                x = torch.from_numpy(window).float().unsqueeze(0).unsqueeze(-1).to(device)
                pred = model(x).cpu().numpy().reshape(-1)[0]
                preds_scaled.append(pred)
                window = np.concatenate([window[1:], np.array([pred], dtype=np.float32)])

            preds_scaled = np.array(preds_scaled, dtype=np.float32)
            preds_inv = scaler.inverse_transform(preds_scaled.reshape(-1, 1)).reshape(-1)

            all_preds.append(preds_inv)
            all_gts.append(gt)
            all_ts.append(df['Datetime'].values[start + LOOKBACK:start + LOOKBACK + PRED_STEPS])

            mse = np.mean((preds_inv - gt) ** 2)
            mae = np.mean(np.abs(preds_inv - gt))
            print(f"    样本 {s_idx+1}/{N_SAMPLES}: start={start}, MSE={mse:.4f}, MAE={mae:.4f}")

    results[target_name] = {
        'preds': all_preds,
        'gts': all_gts,
        'ts': all_ts,
        'col_name': col_name,
        'series': series,
        'sample_starts': sample_starts,
    }

# ========================== 指标汇总 ==========================
print("\n[3/4] 指标汇总:")
for target_name, data in results.items():
    all_preds = np.array(data['preds'])
    all_gts = np.array(data['gts'])
    mse = np.mean((all_preds - all_gts) ** 2)
    mae = np.mean(np.abs(all_preds - all_gts))
    print(f"  {target_name:>6}: MSE={mse:.4f}, MAE={mae:.4f}")

# ========================== 可视化 ==========================
print("\n[4/4] 生成可视化...")

# --- 图1: 三个目标各取第一个样本的 GT vs Pred ---
fig, axes = plt.subplots(len(results), 1, figsize=(16, 4 * len(results)), dpi=120)
if len(results) == 1:
    axes = [axes]

for ax, (target_name, data) in zip(axes, results.items()):
    ts_pred = pd.to_datetime(data['ts'][0])
    gt = data['gts'][0]
    pred = data['preds'][0]

    # 画一段历史
    start = int(data['sample_starts'][0])
    history_len = min(200, start)
    ts_hist = pd.to_datetime(df['Datetime'].values[start + LOOKBACK - history_len:start + LOOKBACK])
    hist_vals = data['series'][start + LOOKBACK - history_len:start + LOOKBACK]

    ax.plot(ts_hist, hist_vals, 'b-', lw=1, alpha=0.7, label='历史 (History)')
    ax.plot(ts_pred, gt, 'g-', lw=2, label='真实值 (Ground Truth)')
    ax.plot(ts_pred, pred, 'r--', lw=2, label='预测值 (Prediction)')
    ax.axvline(x=ts_pred[0], color='gray', ls=':', alpha=0.6)
    ax.set_ylabel(data['col_name'], fontsize=10)
    ax.set_title(f'LSTM: {target_name} ({data["col_name"]})', fontsize=12)
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(DateFormatter('%m-%d %H:%M'))

fig.suptitle('LSTM Forecast: GT vs Prediction', fontsize=14, fontweight='bold')
plt.tight_layout()
save_path = OUTPUT_DIR / 'lstm_forecast_overview.png'
plt.savefig(save_path, bbox_inches='tight')
plt.close()
print(f"  {save_path}")

# --- 图2: 每个 target 多样本对比 ---
for target_name, data in results.items():
    n = len(data['preds'])
    fig, axes = plt.subplots(n, 1, figsize=(16, 3 * n), dpi=120)
    if n == 1:
        axes = [axes]

    for i, ax in enumerate(axes):
        ts_pred = pd.to_datetime(data['ts'][i])
        gt = data['gts'][i]
        pred = data['preds'][i]

        # 历史
        start = int(data['sample_starts'][i])
        hist_len = min(100, LOOKBACK)
        ts_hist = pd.to_datetime(df['Datetime'].values[start + LOOKBACK - hist_len:start + LOOKBACK])
        hist_vals = data['series'][start + LOOKBACK - hist_len:start + LOOKBACK]

        ax.plot(ts_hist, hist_vals, 'b-', lw=1, alpha=0.7, label='History')
        ax.plot(ts_pred, gt, 'g-', lw=1.8, label='Ground Truth')
        ax.plot(ts_pred, pred, 'r--', lw=1.8, label='Prediction')
        ax.axvline(x=ts_pred[0], color='gray', ls=':', alpha=0.5)
        ax.set_ylabel(data['col_name'], fontsize=9)
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_title(f'Sample {i+1} (start={start})', fontsize=9)
        ax.xaxis.set_major_formatter(DateFormatter('%m-%d %H:%M'))

    fig.suptitle(f'LSTM {target_name}: GT vs Prediction (多样本)', fontsize=13, fontweight='bold')
    plt.tight_layout()
    save_path = OUTPUT_DIR / f'lstm_{target_name}_gt_vs_pred.png'
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"  {save_path}")

# --- 图3: 误差分析 ---
fig, axes = plt.subplots(len(results), 2, figsize=(14, 4 * len(results)), dpi=120)
if len(results) == 1:
    axes = axes.reshape(1, -1)

for row, (target_name, data) in enumerate(results.items()):
    all_preds = np.array(data['preds'])
    all_gts = np.array(data['gts'])
    errors = (all_preds - all_gts).flatten()

    axes[row, 0].hist(errors, bins=50, color='steelblue', alpha=0.7, edgecolor='white')
    axes[row, 0].axvline(x=0, color='red', ls='--', alpha=0.7)
    axes[row, 0].set_title(f'{target_name} 误差分布')
    axes[row, 0].set_xlabel('Error')
    axes[row, 0].set_ylabel('Count')

    step_mae = np.mean(np.abs(all_preds - all_gts), axis=0)
    axes[row, 1].plot(range(1, PRED_STEPS + 1), step_mae, 'o-', color='darkorange', ms=2)
    axes[row, 1].set_title(f'{target_name} 逐步 MAE')
    axes[row, 1].set_xlabel('Prediction Step')
    axes[row, 1].set_ylabel('MAE')
    axes[row, 1].grid(True, alpha=0.3)

plt.tight_layout()
save_path = OUTPUT_DIR / 'lstm_error_analysis.png'
plt.savefig(save_path, bbox_inches='tight')
plt.close()
print(f"  {save_path}")

# --- 保存 CSV ---
for target_name, data in results.items():
    out_df = pd.DataFrame({'Datetime': pd.to_datetime(data['ts'][0])})
    out_df[f'{target_name}_gt'] = data['gts'][0]
    out_df[f'{target_name}_pred'] = data['preds'][0]
    csv_path = OUTPUT_DIR / f'lstm_{target_name}_predictions.csv'
    out_df.to_csv(csv_path, index=False, encoding='utf-8-sig')

print(f"\n所有结果保存在: {OUTPUT_DIR}/")
print("完成!")
