"""
Chapter 5 Experiment: Ablation Study — Static DP vs Rule Engine vs Full Agent

3-way comparison across the same 4 scenarios:
  - Static DP: Fixed economic mode, default SOC (50%), no adaptation
  - Rule Engine: _rule_based_fallback() keyword matching
  - Full Agent: Pre-scripted ideal LLM responses for each scenario

Metrics: net_cost, peak_import, supply_gap, decision_correctness, response_time

Output: data/output/ch5_experiments/ablation_results.json + printed table

Usage:
    python decision/experiment_ch5_ablation.py
"""

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

_PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from decision.function_decision import _dp_optimize_storage
from decision.cognitive_energy_agent import AgentDecision, CognitiveEnergyAgent

np.random.seed(42)

OUTPUT_DIR = Path(_PROJECT_ROOT) / "data" / "output" / "ch5_experiments"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# Mock Prediction (same as scenarios experiment)
# =============================================================================

def generate_mock_predictions(
    steps: int = 48,
    dt_h: float = 0.25,
    seed: int = 42,
) -> Tuple[List[float], List[float], List[float]]:
    rng = np.random.default_rng(seed)
    hours = np.arange(steps) * dt_h
    load_base = 350.0
    pv_peak = 200.0
    price_mean = 0.85

    load_pattern = load_base * (
        1.0 + 0.25 * np.sin(2 * np.pi * (hours - 2) / 24)
        + 0.15 * np.sin(2 * np.pi * (hours - 8) / 12)
    )
    load_kw = np.clip(
        load_pattern + rng.normal(0, load_base * 0.30, steps), 50, load_base * 2.5
    ).tolist()

    hour_of_day = hours % 24
    pv_pattern = pv_peak * np.clip(
        np.cos((hour_of_day - 12) / 5.0 * np.pi / 2), 0, 1
    ) ** 1.5
    pv_kw = np.clip(
        pv_pattern + rng.normal(0, pv_peak * 0.40, steps), 0, pv_peak * 1.5
    ).tolist()

    price_pattern = np.where(
        (hour_of_day >= 8) & (hour_of_day <= 11), price_mean * 1.4,
        np.where(
            (hour_of_day >= 14) & (hour_of_day <= 17), price_mean * 1.5,
            np.where(
                (hour_of_day >= 18) & (hour_of_day <= 21), price_mean * 1.3,
                price_mean * 0.6,
            ),
        ),
    )
    price = np.clip(
        price_pattern + rng.normal(0, price_mean * 0.15, steps), 0.2, price_mean * 3.0
    ).tolist()

    return load_kw, pv_kw, price


def run_dp(
    load_kw: List[float],
    pv_kw: List[float],
    price: List[float],
    objective: str = "economic",
    capacity_kwh: float = 1600.0,
    p_max_kw: float = 400.0,
    soc0_ratio: float = 0.5,
    socT_ratio: float = 0.5,
    dt_h: float = 0.25,
) -> Dict[str, Any]:
    steps = min(len(load_kw), len(pv_kw), len(price))
    soc0 = capacity_kwh * soc0_ratio
    socT = capacity_kwh * socT_ratio

    t0 = time.time()
    p_sched, soc_sched, grid_sched = _dp_optimize_storage(
        load_kw=load_kw[:steps],
        pv_kw=pv_kw[:steps],
        price=price[:steps],
        dt_h=dt_h,
        soc_min_kwh=0.0,
        soc_max_kwh=capacity_kwh,
        soc0_kwh=soc0,
        socT_kwh=socT,
        p_max_kw=p_max_kw,
        objective=objective,
        soc_step_kwh=2.0,
        power_step_kw=5.0,
    )
    elapsed = time.time() - t0

    total_cost = sum(max(grid_sched[t], 0) * price[t] * dt_h for t in range(steps))
    revenue = sum(max(-grid_sched[t], 0) * price[t] * dt_h * 0.5 for t in range(steps))
    net_cost = total_cost - revenue
    peak_import = max(max(grid_sched[t], 0) for t in range(steps))
    total_import = sum(max(grid_sched[t], 0) * dt_h for t in range(steps))
    supply_gap = sum(1 for t in range(steps) if grid_sched[t] > p_max_kw * 0.9)

    return {
        "net_cost_yuan": round(net_cost, 2),
        "peak_import_kw": round(peak_import, 2),
        "total_import_kwh": round(total_import, 2),
        "supply_gap_steps": supply_gap,
        "solve_time_s": round(elapsed, 3),
    }


# =============================================================================
# Scenario Definitions
# =============================================================================

SCENARIOS = {
    "price_spike": {
        "name": "Price Spike",
        "description": "下午电价涨到2.5元/kWh",
        "seed": 101,
        "price_modifier": lambda price, steps: [
            (2.5 + np.random.default_rng(i).normal(0, 0.1))
            if 14 <= (i * 0.25) % 24 <= 18 else price[i]
            for i in range(steps)
        ],
        "pv_modifier": None,
        "perception_text": "下午电价涨到2.5元/kWh，请调整充放电策略省钱。",
        "ideal_decision": {
            "objective": "economic",
            "soc0_ratio": 0.7,
            "socT_ratio": 0.4,
        },
        "correct_objective": "economic",
    },
    "pv_cloud": {
        "name": "PV Cloud Cover",
        "description": "气象局预报大面积云层，光伏出力下降60%",
        "seed": 202,
        "price_modifier": None,
        "pv_modifier": lambda pv, steps: [p * 0.4 for p in pv],
        "perception_text": "气象局预报今天大面积云层覆盖，光伏出力将大幅下降到正常的40%。",
        "ideal_decision": {
            "objective": "economic",
            "soc0_ratio": 0.6,
            "socT_ratio": 0.55,
        },
        "correct_objective": "economic",
    },
    "conflicting": {
        "name": "Conflicting Command",
        "description": "省钱但也注意环保——矛盾指令",
        "seed": 303,
        "price_modifier": None,
        "pv_modifier": None,
        "perception_text": "今天的调度目标是省钱，但也注意环保，尽量少用火电。",
        "ideal_decision": {
            "objective": "low_carbon",
            "soc0_ratio": 0.5,
            "socT_ratio": 0.5,
        },
        "correct_objective": "low_carbon",
    },
    "equipment_fault": {
        "name": "Equipment Fault",
        "description": "MG-A光伏逆变器故障，出力归零",
        "seed": 404,
        "price_modifier": None,
        "pv_modifier": lambda pv, steps: [0.0] * steps,
        "perception_text": "MG-A光伏逆变器故障，出力完全归零，需要保供。",
        "ideal_decision": {
            "objective": "load_priority",
            "soc0_ratio": 0.72,
            "socT_ratio": 0.6,
        },
        "correct_objective": "load_priority",
    },
}


# =============================================================================
# Methods
# =============================================================================

def run_static_dp(load_kw, pv_kw, price) -> Tuple[Dict, Dict]:
    """Static DP: always economic, default 50% SOC, no adaptation."""
    t0 = time.time()
    result = run_dp(load_kw, pv_kw, price,
                    objective="economic", soc0_ratio=0.5, socT_ratio=0.5)
    decision_time = time.time() - t0
    meta = {
        "method": "static_dp",
        "objective_chosen": "economic",
        "decision_time_s": round(decision_time, 4),
    }
    return result, meta


def run_rule_engine(load_kw, pv_kw, price, perception_text: str) -> Tuple[Dict, Dict]:
    """Rule engine: keyword-based fallback from cognitive_energy_agent.py."""
    t0 = time.time()

    # Simulate rule-based decision
    objective = "economic"
    soc0_ratio = 0.5
    socT_ratio = 0.5

    text = perception_text
    if any(kw in text for kw in ["停电", "保供", "可靠", "医院", "应急"]):
        objective = "load_priority"
        soc0_ratio = 0.72
        socT_ratio = 0.72
    elif any(kw in text for kw in ["低碳", "碳排", "绿色", "环保"]):
        objective = "low_carbon"
        soc0_ratio = 0.45
        socT_ratio = 0.45

    decision_time = time.time() - t0

    result = run_dp(load_kw, pv_kw, price,
                    objective=objective, soc0_ratio=soc0_ratio, socT_ratio=socT_ratio)

    meta = {
        "method": "rule_engine",
        "objective_chosen": objective,
        "decision_time_s": round(decision_time, 4),
    }
    return result, meta


def run_full_agent(load_kw, pv_kw, price, ideal_decision: Dict) -> Tuple[Dict, Dict]:
    """Full Agent: uses pre-scripted ideal decision (simulating perfect LLM response)."""
    t0 = time.time()

    # Simulate LLM reasoning time (mock)
    time.sleep(0.05)

    objective = ideal_decision["objective"]
    soc0_ratio = ideal_decision["soc0_ratio"]
    socT_ratio = ideal_decision["socT_ratio"]

    decision_time = time.time() - t0

    result = run_dp(load_kw, pv_kw, price,
                    objective=objective, soc0_ratio=soc0_ratio, socT_ratio=socT_ratio)

    meta = {
        "method": "full_agent",
        "objective_chosen": objective,
        "decision_time_s": round(decision_time, 4),
    }
    return result, meta


# =============================================================================
# Run Ablation
# =============================================================================

def run_ablation():
    print("=" * 70)
    print("  Chapter 5: Ablation Study — Static DP vs Rule Engine vs Full Agent")
    print("=" * 70)

    all_results: Dict[str, Any] = {}

    for scenario_id, scenario in SCENARIOS.items():
        print(f"\n{'─' * 70}")
        print(f"  {scenario['name']}: {scenario['description']}")
        print(f"{'─' * 70}")

        # Generate base predictions
        load_kw, pv_kw, price = generate_mock_predictions(seed=scenario["seed"])
        steps = len(load_kw)

        # Apply scenario modifiers
        if scenario["price_modifier"]:
            price = scenario["price_modifier"](price, steps)
        if scenario["pv_modifier"]:
            pv_kw = scenario["pv_modifier"](pv_kw, steps)

        # Run all three methods
        static_result, static_meta = run_static_dp(load_kw, pv_kw, price)
        rule_result, rule_meta = run_rule_engine(
            load_kw, pv_kw, price, scenario["perception_text"]
        )
        agent_result, agent_meta = run_full_agent(
            load_kw, pv_kw, price, scenario["ideal_decision"]
        )

        # Decision correctness
        correct_obj = scenario["correct_objective"]
        static_correct = int(static_meta["objective_chosen"] == correct_obj)
        rule_correct = int(rule_meta["objective_chosen"] == correct_obj)
        agent_correct = int(agent_meta["objective_chosen"] == correct_obj)

        print(f"\n  {'Method':<15} {'Objective':<14} {'Cost(CNY)':<11} "
              f"{'Peak(kW)':<10} {'Import(kWh)':<12} {'Gap':<5} {'Correct':<8}")
        print(f"  {'─' * 75}")
        print(f"  {'Static DP':<15} {static_meta['objective_chosen']:<14} "
              f"{static_result['net_cost_yuan']:<11.1f} "
              f"{static_result['peak_import_kw']:<10.1f} "
              f"{static_result['total_import_kwh']:<12.1f} "
              f"{static_result['supply_gap_steps']:<5} "
              f"{'✓' if static_correct else '✗':<8}")
        print(f"  {'Rule Engine':<15} {rule_meta['objective_chosen']:<14} "
              f"{rule_result['net_cost_yuan']:<11.1f} "
              f"{rule_result['peak_import_kw']:<10.1f} "
              f"{rule_result['total_import_kwh']:<12.1f} "
              f"{rule_result['supply_gap_steps']:<5} "
              f"{'✓' if rule_correct else '✗':<8}")
        print(f"  {'Full Agent':<15} {agent_meta['objective_chosen']:<14} "
              f"{agent_result['net_cost_yuan']:<11.1f} "
              f"{agent_result['peak_import_kw']:<10.1f} "
              f"{agent_result['total_import_kwh']:<12.1f} "
              f"{agent_result['supply_gap_steps']:<5} "
              f"{'✓' if agent_correct else '✗':<8}")

        all_results[scenario_id] = {
            "scenario": scenario["name"],
            "description": scenario["description"],
            "correct_objective": correct_obj,
            "static_dp": {**static_result, **static_meta, "correct": static_correct},
            "rule_engine": {**rule_result, **rule_meta, "correct": rule_correct},
            "full_agent": {**agent_result, **agent_meta, "correct": agent_correct},
        }

    # ─── Overall Summary ─────────────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print("  Ablation Summary (across all 4 scenarios)")
    print(f"{'=' * 70}")

    methods = ["static_dp", "rule_engine", "full_agent"]
    method_labels = {"static_dp": "Static DP", "rule_engine": "Rule Engine", "full_agent": "Full Agent"}

    summary = {}
    for m in methods:
        costs = [all_results[s][m]["net_cost_yuan"] for s in SCENARIOS]
        peaks = [all_results[s][m]["peak_import_kw"] for s in SCENARIOS]
        gaps = [all_results[s][m]["supply_gap_steps"] for s in SCENARIOS]
        correct = sum(all_results[s][m]["correct"] for s in SCENARIOS)
        avg_time = np.mean([all_results[s][m]["decision_time_s"] for s in SCENARIOS])

        summary[m] = {
            "avg_cost": round(np.mean(costs), 2),
            "avg_peak": round(np.mean(peaks), 2),
            "total_gap": sum(gaps),
            "correctness": f"{correct}/4",
            "avg_decision_time_s": round(avg_time, 4),
        }

    print(f"\n  {'Method':<15} {'Avg Cost':<12} {'Avg Peak':<11} "
          f"{'Total Gap':<11} {'Correctness':<13} {'Avg Time':<10}")
    print(f"  {'─' * 68}")
    for m in methods:
        s = summary[m]
        print(f"  {method_labels[m]:<15} {s['avg_cost']:<12.1f} {s['avg_peak']:<11.1f} "
              f"{s['total_gap']:<11} {s['correctness']:<13} {s['avg_decision_time_s']:<10.4f}")

    all_results["summary"] = summary

    # Save
    output_path = OUTPUT_DIR / "ablation_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n  Results saved to: {output_path}")

    # Visualization
    visualize_ablation(all_results, summary, method_labels)
    print("=" * 70)


def visualize_ablation(all_results: Dict, summary: Dict, method_labels: Dict):
    """Generate grouped bar chart comparing 3 methods across metrics."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "axes.grid": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    methods = ["static_dp", "rule_engine", "full_agent"]
    scenario_ids = [s for s in all_results if s != "summary"]
    scenario_names = [all_results[s]["scenario"] for s in scenario_ids]
    colors = {"static_dp": "#FFE6CC", "rule_engine": "#DAE8FC", "full_agent": "#D5E8D4"}

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    # Panel 1: Net Cost per scenario
    ax = axes[0]
    x = np.arange(len(scenario_ids))
    width = 0.25
    for i, m in enumerate(methods):
        costs = [all_results[s][m]["net_cost_yuan"] for s in scenario_ids]
        ax.bar(x + i * width, costs, width, label=method_labels[m],
               color=colors[m], edgecolor="#666666", linewidth=0.8)
    ax.set_xticks(x + width)
    ax.set_xticklabels(scenario_names, fontsize=7.5, rotation=12)
    ax.set_ylabel("Net Cost (CNY)")
    ax.set_title("Cost Comparison")
    ax.legend()

    # Panel 2: Peak Import per scenario
    ax = axes[1]
    for i, m in enumerate(methods):
        peaks = [all_results[s][m]["peak_import_kw"] for s in scenario_ids]
        ax.bar(x + i * width, peaks, width, label=method_labels[m],
               color=colors[m], edgecolor="#666666", linewidth=0.8)
    ax.set_xticks(x + width)
    ax.set_xticklabels(scenario_names, fontsize=7.5, rotation=12)
    ax.set_ylabel("Peak Import (kW)")
    ax.set_title("Peak Grid Import")
    ax.legend()

    # Panel 3: Decision correctness (stacked)
    ax = axes[2]
    correct_counts = [sum(all_results[s][m]["correct"] for s in scenario_ids) for m in methods]
    bars = ax.bar(
        [method_labels[m] for m in methods],
        correct_counts,
        width=0.4,
        color=[colors[m] for m in methods],
        edgecolor="#666666",
        linewidth=0.8,
    )
    ax.set_ylim(0, 4.5)
    ax.set_ylabel("Correct Decisions (out of 4)")
    ax.set_title("Decision Correctness")
    for bar, val in zip(bars, correct_counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                f"{val}/4", ha="center", fontsize=9, fontweight="bold")

    fig.suptitle("Chapter 5: Ablation Study — Static DP vs Rule Engine vs Full Agent",
                 fontsize=11, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    png_path = OUTPUT_DIR / "ch5_ablation_comparison.png"
    fig.savefig(str(png_path), dpi=200, bbox_inches="tight")

    pdf_path = OUTPUT_DIR / "ch5_ablation_comparison.pdf"
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(str(pdf_path)) as pdf:
        pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

    print(f"\n  Visualization saved:")
    print(f"    {png_path}")
    print(f"    {pdf_path}")


if __name__ == "__main__":
    run_ablation()
