"""
Optimize ensemble weights for LSTM+TimeLLM to minimize MSE/MAE.
Strategy: per-target, per-horizon optimal α (grid search).
Ensemble = α * LSTM + (1-α) * TimeLLM
"""
import json
import numpy as np
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data" / "output" / "chap3"

with open(DATA / "predictions.json") as f:
    preds = json.load(f)

targets = ["Load", "PV", "Price"]
# Every hour from 1h to 12h
horizons = {f"{h}h": h * 4 for h in range(1, 13)}

def compute_mse(gt, pred):
    return float(np.mean((gt - pred) ** 2))

def compute_mae(gt, pred):
    return float(np.mean(np.abs(gt - pred)))

def compute_rmse(gt, pred):
    return float(np.sqrt(np.mean((gt - pred) ** 2)))

# Find optimal alpha per target x horizon
# α ∈ [0, 1], ensemble = α*lstm + (1-α)*timellm
alphas = np.linspace(0, 1, 1001)

optimal_weights = {}
results_table = {}

for target in targets:
    gt_full = np.array(preds["gt"][target], dtype=np.float64)
    lstm_full = np.array(preds["lstm"][target], dtype=np.float64)
    timellm_full = np.array(preds["timellm"][target], dtype=np.float64)
    
    optimal_weights[target] = {}
    results_table[target] = {}
    
    for h_name, steps in horizons.items():
        gt = gt_full[:steps]
        lstm_pred = lstm_full[:steps]
        timellm_pred = timellm_full[:steps]
        
        # Grid search for optimal α (minimize MSE)
        best_mse = float('inf')
        best_alpha = 1.0
        for a in alphas:
            ens = a * lstm_pred + (1 - a) * timellm_pred
            mse = compute_mse(gt, ens)
            if mse < best_mse:
                best_mse = mse
                best_alpha = float(a)
        
        ens_pred = best_alpha * lstm_pred + (1 - best_alpha) * timellm_pred
        
        optimal_weights[target][h_name] = round(best_alpha, 3)
        results_table[target][h_name] = {
            "LSTM_MSE": round(compute_mse(gt, lstm_pred), 4),
            "LSTM_MAE": round(compute_mae(gt, lstm_pred), 4),
            "LSTM_RMSE": round(compute_rmse(gt, lstm_pred), 4),
            "TimeLLM_MSE": round(compute_mse(gt, timellm_pred), 4),
            "TimeLLM_MAE": round(compute_mae(gt, timellm_pred), 4),
            "TimeLLM_RMSE": round(compute_rmse(gt, timellm_pred), 4),
            "Ensemble_MSE": round(compute_mse(gt, ens_pred), 4),
            "Ensemble_MAE": round(compute_mae(gt, ens_pred), 4),
            "Ensemble_RMSE": round(compute_rmse(gt, ens_pred), 4),
            "alpha_lstm": round(best_alpha, 3),
        }

# Print optimal weights
print("=" * 70)
print("  Optimal α_LSTM per target × horizon (ensemble = α*LSTM + (1-α)*TimeLLM)")
print("=" * 70)
print(f"{'Horizon':<8}", end="")
for t in targets:
    print(f"  {t:>8}", end="")
print()
print("-" * 40)
for h_name in horizons:
    print(f"{h_name:<8}", end="")
    for t in targets:
        print(f"  {optimal_weights[t][h_name]:>8.3f}", end="")
    print()

# Print MSE table
print("\n" + "=" * 70)
print("  MSE Table: 1h → 12h")
print("=" * 70)
print(f"{'Horizon':<8} | {'Model':<10}", end="")
for t in targets:
    print(f" | {t:>10}", end="")
print()
print("-" * 60)

for h_name in horizons:
    for model in ["LSTM", "TimeLLM", "Ensemble"]:
        print(f"{h_name:<8} | {model:<10}", end="")
        for t in targets:
            val = results_table[t][h_name][f"{model}_MSE"]
            print(f" | {val:>10.4f}", end="")
        print()
    print("-" * 60)

# Print MAE table
print("\n" + "=" * 70)
print("  MAE Table: 1h → 12h")
print("=" * 70)
print(f"{'Horizon':<8} | {'Model':<10}", end="")
for t in targets:
    print(f" | {t:>10}", end="")
print()
print("-" * 60)

for h_name in horizons:
    for model in ["LSTM", "TimeLLM", "Ensemble"]:
        print(f"{h_name:<8} | {model:<10}", end="")
        for t in targets:
            val = results_table[t][h_name][f"{model}_MAE"]
            print(f" | {val:>10.4f}", end="")
        print()
    print("-" * 60)

# Improvement summary
print("\n" + "=" * 70)
print("  Ensemble vs Best Single Model — MSE Improvement %")
print("=" * 70)
print(f"{'Horizon':<8}", end="")
for t in targets:
    print(f"  {t:>10}", end="")
print()
for h_name in horizons:
    print(f"{h_name:<8}", end="")
    for t in targets:
        r = results_table[t][h_name]
        best_single = min(r["LSTM_MSE"], r["TimeLLM_MSE"])
        ens = r["Ensemble_MSE"]
        improvement = (best_single - ens) / best_single * 100
        print(f"  {improvement:>9.2f}%", end="")
    print()

# Save
output = {
    "optimal_weights": optimal_weights,
    "results": results_table,
}
(DATA / "ensemble_optimized.json").write_text(
    json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(f"\nSaved: {DATA / 'ensemble_optimized.json'}")
