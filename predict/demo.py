"""
Enhanced Prediction Demo — Full Pipeline Test

Demonstrates:
  1. Predictor: select numerical model (LSTM / TimeLLM / ensemble)
  2. EnhancedPredictor: VLM reads multimodal external info → correction
  3. EnhancedPredictor: VLM explains forecast curves
"""

import sys
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import numpy as np

from predict.predictor import Predictor
from predict.enhanced_predictor import (
    EnhancedPredictor,
    CorrectionFactors,
    PredictionResult,
)
from llm.llm_client import LLMClient

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
CSV_PATH = DATA_DIR / "vpp_24h15min_data.csv"

DEMO_WEATHER_TEXT = """
【天气预警】明日（2026-05-05）冷空气南下，本市气温骤降至-5°C，较今日下降15°C。
市气象台发布大风蓝色预警，预计明日凌晨至午后持续5-6级北风，阵风可达8级。
全天多云转阴，午后局部小雪。

【电网通知】因极端天气，工业园区部分企业提前启动供暖设备，预计采暖负荷较正常增长20%-30%。
居民区电采暖需求同步上升。

【光伏影响】受云层和降雪影响，明日光伏出力预计较晴天工况下降60%-70%。
"""

DEMO_PDF_PATH = str(ROOT_DIR / "assets" / "33bus test system.pdf")
DEMO_CSV_PATH = str(DATA_DIR / "output" / "Load_forecast_12h.csv")


def demo_predictor_only():
    """Demo 1: Pure numerical predictor with model selection."""
    print("=" * 70)
    print("  Demo 1: Predictor — Numerical Model Selection")
    print("=" * 70)

    predictor = Predictor()

    print("\n[LSTM] Running LSTM forecast...")
    try:
        lstm_result = predictor.forecast(
            csv_path=str(CSV_PATH),
            targets=["Load", "PV"],
            steps=48,
            lookback=96,
            method="lstm",
        )
        for t, v in lstm_result.items():
            print(f"  {t}: {min(v):.1f} ~ {max(v):.1f} kW ({len(v)} steps)")
    except Exception as e:
        print(f"  LSTM failed: {e}")
        lstm_result = None

    print("\n[TimeLLM] Skipped (requires LLAMA weights loaded)")
    print("  To run: predictor.forecast(..., method='timellm')")
    print("  Ensemble: predictor.forecast(..., method='mean') or method='weighted'")

    return lstm_result


def demo_enhanced_full():
    """Demo 2: Full VLM-enhanced pipeline."""
    print("\n" + "=" * 70)
    print("  Demo 2: EnhancedPredictor — VLM Augmented Pipeline")
    print("=" * 70)

    llm = LLMClient()
    print(f"\n  LLM Client: {'available' if llm.available else 'NOT configured'}")
    print(f"  Base URL:   {llm.base_url}")
    print(f"  Model:      {llm.model_name}")

    enhanced = EnhancedPredictor(llm_client=llm)

    # External sources: text + optionally PDF/CSV
    external_sources = [DEMO_WEATHER_TEXT]
    if Path(DEMO_PDF_PATH).exists():
        external_sources.append(DEMO_PDF_PATH)
        print(f"\n  External source [PDF]: {DEMO_PDF_PATH}")
    if Path(DEMO_CSV_PATH).exists():
        external_sources.append(DEMO_CSV_PATH)
        print(f"  External source [CSV]: {DEMO_CSV_PATH}")
    print(f"  External source [Text]: weather alert ({len(DEMO_WEATHER_TEXT)} chars)")

    print("\n  Running enhanced prediction pipeline...")
    result = enhanced.run(
        csv_path=str(CSV_PATH),
        targets=["Load", "PV"],
        steps=48,
        lookback=96,
        method="lstm",
        external_sources=external_sources,
        explain=True,
    )

    print(f"\n  Result: ok={result.ok}, message={result.message}")
    if result.warnings:
        print(f"  Warnings: {result.warnings}")

    if result.ok:
        print("\n  [Raw Forecast]")
        for t, v in result.raw_forecast.items():
            print(f"    {t}: {min(v):.1f} ~ {max(v):.1f} kW")

        print("\n  [Corrected Forecast]")
        for t, v in result.corrected_forecast.items():
            print(f"    {t}: {min(v):.1f} ~ {max(v):.1f} kW")

        print(f"\n  [Correction Factors]")
        print(f"    Load: x{result.stats['correction_factors']['load']:.2f}")
        print(f"    PV:   x{result.stats['correction_factors']['pv']:.2f}")
        print(f"    Wind: x{result.stats['correction_factors']['wind']:.2f}")
        print(f"    Reason: {result.correction_reason}")

        if result.explanation:
            print(f"\n  [LLM Explanation]")
            print(f"    {result.explanation[:300]}...")
    else:
        print(f"\n  Failed: {result.message}")

    return result


def demo_simulated():
    """Demo 3: Simulated pipeline (no ML/LLM needed)."""
    print("\n" + "=" * 70)
    print("  Demo 3: Simulated Full Pipeline (offline)")
    print("=" * 70)

    steps = 48
    hours = np.linspace(0, 12, steps)
    base_load = 800 + 400 * np.sin((hours - 4) * np.pi / 12) + np.random.normal(0, 20, steps)
    base_pv = np.maximum(0, 350 * np.sin((hours - 2) * np.pi / 10) - 50)
    base_pv = np.maximum(base_pv + np.random.normal(0, 10, steps), 0)

    raw_forecast = {
        "Load": [float(x) for x in base_load],
        "PV": [float(x) for x in base_pv],
    }

    print("\n  [Step 1] Numerical Forecast (simulated)")
    print(f"    Load: {min(raw_forecast['Load']):.1f} ~ {max(raw_forecast['Load']):.1f} kW")
    print(f"    PV:   {min(raw_forecast['PV']):.1f} ~ {max(raw_forecast['PV']):.1f} kW")

    print("\n  [Step 2] External Context")
    print("    " + DEMO_WEATHER_TEXT.strip().split("\n")[0])

    factors = CorrectionFactors(
        load_multiplier=1.25,
        pv_multiplier=0.35,
        wind_multiplier=1.4,
        reason="极寒天气供暖负荷+25%; 阴雪光伏-65%; 大风风电+40%",
    )
    print(f"\n  [Step 3] Correction Factors")
    print(f"    Load: x{factors.load_multiplier} (+{(factors.load_multiplier-1)*100:.0f}%)")
    print(f"    PV:   x{factors.pv_multiplier} ({(factors.pv_multiplier-1)*100:.0f}%)")
    print(f"    Wind: x{factors.wind_multiplier} (+{(factors.wind_multiplier-1)*100:.0f}%)")

    corrected_load = [v * factors.load_multiplier for v in raw_forecast["Load"]]
    corrected_pv = [v * factors.pv_multiplier for v in raw_forecast["PV"]]

    print(f"\n  [Step 4] Corrected Forecast")
    print(f"    Load: {min(corrected_load):.1f} ~ {max(corrected_load):.1f} kW")
    print(f"    PV:   {min(corrected_pv):.1f} ~ {max(corrected_pv):.1f} kW")

    net_raw = max(l - p for l, p in zip(raw_forecast["Load"], raw_forecast["PV"]))
    net_corr = max(l - p for l, p in zip(corrected_load, corrected_pv))
    print(f"\n  [Summary]")
    print(f"    Net load peak (raw):       {net_raw:.1f} kW")
    print(f"    Net load peak (corrected): {net_corr:.1f} kW")
    print(f"    Peak increase: +{(net_corr/net_raw - 1)*100:.1f}%")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prediction Pipeline Demo")
    parser.add_argument("--mode", choices=["predictor", "enhanced", "simulated", "all"],
                        default="all")
    args = parser.parse_args()

    if args.mode in ("predictor", "all"):
        demo_predictor_only()
    if args.mode in ("enhanced", "all"):
        demo_enhanced_full()
    if args.mode in ("simulated", "all"):
        demo_simulated()

    print("\n" + "=" * 70)
    print("  Done.")
    print("=" * 70)
