"""
Enhanced Predictor — VLM-Augmented Forecast Pipeline

Combines numerical prediction (from predictor.py) with LLM-based:
  1. Multimodal context reading (PDF, CSV, image, text)
  2. Correction factor generation
  3. Forecast interpretability / explainability
"""

import base64
import io
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd

_PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from predict.predictor import Predictor
from llm.llm_client import LLMClient


@dataclass
class CorrectionFactors:
    load_multiplier: float = 1.0
    pv_multiplier: float = 1.0
    wind_multiplier: float = 1.0
    reason: str = ""


@dataclass
class PredictionResult:
    ok: bool
    message: str
    raw_forecast: Dict[str, List[float]] = field(default_factory=dict)
    corrected_forecast: Dict[str, List[float]] = field(default_factory=dict)
    explanation: str = ""
    correction_reason: str = ""
    external_context: str = ""
    warnings: List[str] = field(default_factory=list)
    stats: Dict = field(default_factory=dict)


def _generate_forecast_chart(
    datetimes: List[str],
    load_kw: List[float],
    pv_kw: List[float],
) -> str:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(12, 5))
        x = range(len(datetimes))
        ax.plot(x, load_kw, label="Load Forecast (kW)", color="#ff6b6b", linewidth=1.5)
        ax.plot(x, pv_kw, label="PV Forecast (kW)", color="#feca57", linewidth=1.5)
        ax.set_xlabel("Time Step (15min)")
        ax.set_ylabel("Power (kW)")
        ax.set_title("12h Load & PV Forecast")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100)
        plt.close(fig)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("utf-8")
    except Exception:
        return ""


class EnhancedPredictor:
    """VLM-augmented prediction pipeline."""

    def __init__(self, llm_client: Optional[LLMClient] = None):
        self.llm = llm_client or LLMClient()
        self.predictor = Predictor()

    def explain_forecast(
        self,
        datetimes: List[str],
        load_forecast: List[float],
        pv_forecast: List[float],
    ) -> str:
        if not self.llm.available:
            return ""

        chart_b64 = _generate_forecast_chart(datetimes, load_forecast, pv_forecast)
        if chart_b64:
            prompt = (
                "你是一个电力系统预测分析专家。请分析这张未来12小时的负荷和光伏预测曲线图，"
                "指出关键特征（如峰谷时段、光伏出力高峰、潜在供需缺口等），"
                "并给出简洁的运行建议。用中文回答，200字以内。"
            )
            try:
                return self.llm.vision(prompt, chart_b64)
            except Exception:
                pass

        summary = (
            f"预测时段: {datetimes[0]} ~ {datetimes[-1]}\n"
            f"负荷范围: {min(load_forecast):.1f} ~ {max(load_forecast):.1f} kW\n"
            f"光伏范围: {min(pv_forecast):.1f} ~ {max(pv_forecast):.1f} kW\n"
            f"净负荷峰值: {max(l - p for l, p in zip(load_forecast, pv_forecast)):.1f} kW"
        )
        prompt = (
            "你是一个电力系统预测分析专家。基于以下12小时预测摘要，"
            "分析关键特征并给出运行建议。用中文，200字以内。\n\n" + summary
        )
        try:
            return self.llm.chat([{"role": "user", "content": prompt}])
        except Exception:
            return ""

    def read_external_context(
        self, sources: List[Union[str, Path]]
    ) -> CorrectionFactors:
        """
        Read multimodal external sources and generate correction factors.

        Each source is auto-detected by type:
          - str not a file path → treated as plain text
          - *.pdf → read via LLM vision (PDF pages as images)
          - *.csv → read as tabular text
          - *.png/*.jpg/*.jpeg/*.gif → read as image
          - otherwise → treated as plain text
        """
        if not sources:
            return CorrectionFactors()
        if not self.llm.available:
            return CorrectionFactors(reason="LLM unavailable, no correction applied")

        context_parts: List[str] = []

        for source in sources:
            source_str = str(source).strip()
            if not source_str:
                continue

            p = Path(source_str)
            if p.exists() and p.is_file():
                suffix = p.suffix.lower()
                read_prompt = (
                    "请提取以下内容中与电力负荷、光伏出力、风电、天气相关的关键信息，"
                    "简要概括。用中文，100字以内。"
                )
                try:
                    if suffix == ".pdf":
                        text = self.llm.read_pdf(read_prompt, source_str)
                    elif suffix == ".csv":
                        text = self.llm.read_csv(read_prompt, source_str)
                    elif suffix in (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"):
                        text = self.llm.read_image(read_prompt, source_str)
                    else:
                        text = p.read_text(encoding="utf-8", errors="ignore")[:2000]
                    context_parts.append(text)
                except Exception as e:
                    context_parts.append(f"[读取失败: {p.name}: {e}]")
            else:
                context_parts.append(source_str)

        if not context_parts:
            return CorrectionFactors()

        combined_context = "\n\n".join(context_parts)

        prompt = (
            "你是一个电力负荷预测专家。根据以下外部信息（天气预报、新闻事件等），"
            "判断对未来12小时电力负荷、光伏出力、风电出力的影响，"
            "输出修正系数。\n\n"
            f"外部信息：\n{combined_context}\n\n"
            "请以JSON格式输出，不要输出其他内容：\n"
            '{"load_multiplier": 1.0, "pv_multiplier": 1.0, "wind_multiplier": 1.0, '
            '"reason": "修正原因简述"}\n\n'
            "规则：\n"
            "- load_multiplier: 气温骤降/极端天气/大型活动→增大(1.1~1.4)，温和天气→接近1.0\n"
            "- pv_multiplier: 阴雨/雾霾→减小(0.3~0.7)，晴天→1.0~1.1\n"
            "- wind_multiplier: 大风预警→增大(1.2~1.6)，无风→减小(0.5~0.8)\n"
            "- 修正幅度应合理，极端情况最多±50%"
        )
        try:
            resp = self.llm.chat([{"role": "user", "content": prompt}])
            resp_clean = resp.strip()
            if resp_clean.startswith("```"):
                resp_clean = resp_clean.split("\n", 1)[-1].rsplit("```", 1)[0]
            data = json.loads(resp_clean)
            return CorrectionFactors(
                load_multiplier=float(data.get("load_multiplier", 1.0)),
                pv_multiplier=float(data.get("pv_multiplier", 1.0)),
                wind_multiplier=float(data.get("wind_multiplier", 1.0)),
                reason=str(data.get("reason", "")),
            )
        except Exception as e:
            return CorrectionFactors(reason=f"LLM correction parse failed: {e}")

    def validate_corrections(
        self, factors: CorrectionFactors, threshold: float = 0.30
    ) -> List[str]:
        """Check if correction factors exceed safety threshold (default ±30%)."""
        alerts: List[str] = []
        for name, value in [
            ("load_multiplier", factors.load_multiplier),
            ("pv_multiplier", factors.pv_multiplier),
            ("wind_multiplier", factors.wind_multiplier),
        ]:
            deviation = abs(value - 1.0)
            if deviation > threshold:
                direction = "上调" if value > 1.0 else "下调"
                alerts.append(
                    f"[安全告警] {name}={value:.2f} ({direction}{deviation*100:.0f}%)，"
                    f"超过阈值±{threshold*100:.0f}%，建议人工复核。原因: {factors.reason}"
                )
        return alerts

    def apply_corrections(
        self, raw: Dict[str, List[float]], factors: CorrectionFactors
    ) -> Dict[str, List[float]]:
        corrected = {}
        for key, values in raw.items():
            if "Load" in key:
                corrected[key] = [v * factors.load_multiplier for v in values]
            elif "PV" in key:
                corrected[key] = [v * factors.pv_multiplier for v in values]
            else:
                corrected[key] = list(values)
        return corrected

    def run(
        self,
        csv_path: str,
        targets: Optional[List[str]] = None,
        steps: int = 48,
        lookback: int = 96,
        method: str = "lstm",
        retrain: bool = False,
        external_sources: Optional[List[Union[str, Path]]] = None,
        explain: bool = True,
    ) -> PredictionResult:
        if targets is None:
            targets = ["Load", "PV"]
        warnings: List[str] = []

        # Step 1: Numerical forecast
        try:
            raw_arrays = self.predictor.forecast(
                csv_path=csv_path,
                targets=targets,
                steps=steps,
                lookback=lookback,
                method=method,
                retrain=retrain,
            )
        except Exception as e:
            return PredictionResult(ok=False, message=f"Forecast failed ({method}): {e}")

        raw_forecast = {k: [float(x) for x in v] for k, v in raw_arrays.items()}

        # Build datetime index
        datetimes = _build_datetimes(csv_path, steps)

        # Step 2: External context → correction factors
        factors = CorrectionFactors()
        if external_sources:
            factors = self.read_external_context(external_sources)
            if factors.reason:
                warnings.append(f"Correction applied: {factors.reason}")

        safety_alerts = self.validate_corrections(factors)
        warnings.extend(safety_alerts)

        if factors.load_multiplier != 1.0 or factors.pv_multiplier != 1.0:
            corrected_forecast = self.apply_corrections(raw_forecast, factors)
        else:
            corrected_forecast = dict(raw_forecast)

        # Step 3: Explainability
        explanation = ""
        if explain:
            load_vals = corrected_forecast.get("Load", raw_forecast.get("Load", []))
            pv_vals = corrected_forecast.get("PV", raw_forecast.get("PV", []))
            if load_vals and pv_vals:
                explanation = self.explain_forecast(datetimes, load_vals, pv_vals)
            if not explanation:
                warnings.append("LLM explanation unavailable")

        stats = {
            "method": method,
            "steps": steps,
            "lookback": lookback,
            "targets": targets,
            "correction_factors": {
                "load": factors.load_multiplier,
                "pv": factors.pv_multiplier,
                "wind": factors.wind_multiplier,
            },
        }

        return PredictionResult(
            ok=True,
            message="ok",
            raw_forecast=raw_forecast,
            corrected_forecast=corrected_forecast,
            explanation=explanation,
            correction_reason=factors.reason,
            external_context="\n".join(str(s) for s in (external_sources or [])),
            warnings=warnings,
            stats=stats,
        )


def _build_datetimes(csv_path: str, steps: int) -> List[str]:
    try:
        df = pd.read_csv(csv_path, encoding="utf-8-sig")
        if "Datetime" in df.columns:
            dt = pd.to_datetime(df["Datetime"], errors="coerce").dropna().sort_values()
            if not dt.empty:
                last = dt.iloc[-1]
                freq = pd.infer_freq(dt)
                if freq is None:
                    freq = "15min"
                future = pd.date_range(
                    last + pd.tseries.frequencies.to_offset(freq),
                    periods=steps, freq=freq,
                )
                return [t.strftime("%Y-%m-%d %H:%M:%S") for t in future]
    except Exception:
        pass
    return [f"T+{i * 15}min" for i in range(steps)]
