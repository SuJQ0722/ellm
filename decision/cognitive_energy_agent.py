"""
Cognitive Energy Agent — LLM-driven intelligent dispatch wrapper.

This module wraps the existing DP-based optimization engine (function_decision.py)
with an LLM Agent layer that provides:
  - Multimodal perception (text, image, PDF)
  - Context-aware intent understanding
  - Automatic parameter mapping (natural language -> optimization params)
  - Explainable decision output

Architecture:
  ┌─────────────────────────────────────────────────────────────┐
  │                   Cognitive Energy Agent                     │
  │  ┌───────────────┐   ┌──────────────┐   ┌──────────────┐   │
  │  │  Perception   │──▶│   Reasoning  │──▶│  Execution   │   │
  │  │ (Multimodal)  │   │  (CoT + Map) │   │ (DP Engine)  │   │
  │  └───────────────┘   └──────────────┘   └──────┬───────┘   │
  │                                                  │           │
  │  ┌───────────────┐   ┌──────────────┐           ▼           │
  │  │    Memory     │◀──│  Explanation │◀── Optimization Result │
  │  │  (Context)    │   │  (NL Report) │                       │
  │  └───────────────┘   └──────────────┘                       │
  └─────────────────────────────────────────────────────────────┘
"""

import json
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from llm.llm_client import LLMClient
from decision.function_decision import (
    build_market_decision_12h,
    build_multi_mg_decision_12h,
    write_market_decision_12h,
    write_multi_mg_decision_12h,
)

logger = logging.getLogger(__name__)

DATA_DIR = os.path.join(_PROJECT_ROOT, "data")


# ─────────────────────────────────────────────────────────────────────────────
# Data Classes
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class SystemState:
    weather: str = "clear"
    grid_status: str = "normal"
    current_objective: str = "economic"
    alert_level: str = "none"
    timestamp: str = ""

    def to_dict(self) -> Dict[str, str]:
        return {
            "weather": self.weather,
            "grid_status": self.grid_status,
            "current_objective": self.current_objective,
            "alert_level": self.alert_level,
            "timestamp": self.timestamp or datetime.now().isoformat(),
        }


@dataclass
class PerceptionInput:
    text: str = ""
    image_description: str = ""
    pdf_summary: str = ""
    sensor_data: str = ""
    source: str = "operator"


@dataclass
class AgentDecision:
    objective: str = "economic"
    cut_edges: List[Tuple[int, int]] = field(default_factory=list)
    tie_capacity_kw: float = 500.0
    soc_initial_override: Optional[float] = None
    soc_final_override: Optional[float] = None
    capacity_kwh: float = 1600.0
    p_max_kw: float = 400.0
    reasoning: str = ""
    confidence: float = 0.0


@dataclass
class AgentReport:
    ok: bool
    decision: AgentDecision
    execution_result: Optional[Dict[str, Any]] = None
    explanation: str = ""
    warnings: List[str] = field(default_factory=list)
    elapsed_seconds: float = 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Context Manager — Long-term memory and state tracking
# ─────────────────────────────────────────────────────────────────────────────


class EnergyAgentContextManager:
    """
    Maintains the agent's operational memory: current system state,
    historical events, and accumulated context for decision-making.
    """

    def __init__(self, max_memory_entries: int = 50):
        self.state = SystemState()
        self.memory: List[Dict[str, str]] = []
        self._max_memory = max_memory_entries

    def update_state(self, **kwargs: str) -> None:
        for key, value in kwargs.items():
            if hasattr(self.state, key):
                setattr(self.state, key, value)
        self.state.timestamp = datetime.now().isoformat()

    def add_event(self, event_type: str, content: str) -> None:
        entry = {
            "type": event_type,
            "content": content,
            "timestamp": datetime.now().isoformat(),
        }
        self.memory.append(entry)
        if len(self.memory) > self._max_memory:
            self.memory = self.memory[-self._max_memory:]

    def get_recent_context(self, n: int = 10) -> str:
        recent = self.memory[-n:]
        if not recent:
            return "No prior events recorded."
        lines = []
        for entry in recent:
            lines.append(f"[{entry['timestamp']}] ({entry['type']}) {entry['content']}")
        return "\n".join(lines)

    def summarize(self) -> str:
        return (
            f"System State: weather={self.state.weather}, "
            f"grid={self.state.grid_status}, "
            f"objective={self.state.current_objective}, "
            f"alert={self.state.alert_level}\n"
            f"Recent Events ({len(self.memory)} total):\n"
            f"{self.get_recent_context(5)}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Cognitive Energy Agent — The "Brain" layer
# ─────────────────────────────────────────────────────────────────────────────


PARAMETER_MAPPING_PROMPT = """You are the AI dispatch controller for a microgrid cluster (Virtual Power Plant).

## Current System State
{system_state}

## Recent Context
{recent_context}

## Available Optimization Objectives
- "economic": Minimize electricity cost (grid import * price). Default mode.
- "low_carbon": Minimize carbon emissions from grid imports. Penalizes grid dependency.
- "load_priority": Maximize supply reliability. Penalizes any unmet load, ignores cost.

## Available Topology Controls
The system is an IEEE 33-bus radial distribution network. Normally operated with these tie-lines open:
- Default cut_edges: [(5,6), (6,26)] — partition into 3 microgrids
- Additional edges can be cut to isolate vulnerable segments

## Storage Parameters
- capacity_kwh: Total battery capacity (default 1600 kWh)
- p_max_kw: Max charge/discharge power (default 400 kW)
- tie_capacity_kw: Inter-microgrid exchange limit (default 500 kW)

## Your Task
Based on the multimodal inputs below, determine the optimal dispatch parameters.
Output STRICTLY valid JSON with these fields:
{{
  "objective": "economic" | "low_carbon" | "load_priority",
  "cut_edges": [[node_a, node_b], ...],
  "tie_capacity_kw": <float>,
  "soc_initial_override": <float or null>,
  "soc_final_override": <float or null>,
  "confidence": <0.0 to 1.0>,
  "reasoning": "<your chain-of-thought reasoning in Chinese, 2-3 sentences>"
}}

## Multimodal Inputs
{inputs}
"""

EXPLANATION_PROMPT = """You are an energy system analyst. Based on the optimization results below,
write a concise operational briefing (in Chinese, under 150 characters) for the human dispatcher.

Include: what changed, expected impact, and any trade-offs.

## Strategy Reasoning
{reasoning}

## Optimization Statistics
{stats}

## Previous Objective
{previous_objective}

## New Objective
{new_objective}

Write the briefing directly, no headers or formatting."""


class CognitiveEnergyAgent:
    """
    LLM-augmented decision agent that bridges natural language inputs
    and the mathematical optimization engine.

    Workflow:
      1. perceive()    — Ingest multimodal inputs (text, images, PDFs)
      2. reason()      — LLM maps inputs to optimization parameters
      3. execute()     — Call DP engine with mapped parameters
      4. explain()     — LLM translates results to human-readable report
    """

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        context: Optional[EnergyAgentContextManager] = None,
        data_dir: str = DATA_DIR,
    ):
        self.llm = llm_client or LLMClient()
        self.context = context or EnergyAgentContextManager()
        self.data_dir = data_dir

    # ─── Stage 1: Perception ─────────────────────────────────────────────

    def perceive(self, inputs: List[PerceptionInput]) -> str:
        """
        Fuse multimodal inputs into a unified text description.
        In production, this stage would invoke vision models for images
        and OCR/parsing for PDFs. Here we aggregate pre-processed descriptions.
        """
        parts = []
        for inp in inputs:
            if inp.text:
                parts.append(f"[Operator Command ({inp.source})]: {inp.text}")
            if inp.image_description:
                parts.append(f"[Visual/Satellite Input]: {inp.image_description}")
            if inp.pdf_summary:
                parts.append(f"[Document/PDF]: {inp.pdf_summary}")
            if inp.sensor_data:
                parts.append(f"[Sensor Data]: {inp.sensor_data}")

        fused = "\n".join(parts)
        self.context.add_event("perception", fused[:500])
        return fused

    def perceive_image(self, image_path: str, prompt: str = "") -> str:
        """Use LLM vision to analyze an image (satellite, weather map, etc.)."""
        if not self.llm.available:
            return f"[Image at {image_path} — LLM unavailable for vision analysis]"
        try:
            description = self.llm.read_image(
                prompt or "Describe this weather/satellite image and assess risk to power grid operations.",
                image_path,
            )
            self.context.add_event("vision", description[:300])
            return description
        except Exception as exc:
            logger.warning(f"Vision analysis failed: {exc}")
            return f"[Image analysis failed: {exc}]"

    def perceive_pdf(self, pdf_path: str, prompt: str = "") -> str:
        """Use LLM to extract key information from a PDF document."""
        if not self.llm.available:
            return f"[PDF at {pdf_path} — LLM unavailable]"
        try:
            summary = self.llm.read_pdf(
                prompt or "Extract key alerts, risk warnings, and operational instructions from this document.",
                pdf_path,
            )
            self.context.add_event("document", summary[:300])
            return summary
        except Exception as exc:
            logger.warning(f"PDF reading failed: {exc}")
            return f"[PDF reading failed: {exc}]"

    # ─── Stage 2: Reasoning (Intent -> Parameters) ───────────────────────

    def reason(self, perception_text: str) -> AgentDecision:
        """
        Use LLM Chain-of-Thought to map multimodal perception
        into concrete optimization parameters.
        """
        prompt = PARAMETER_MAPPING_PROMPT.format(
            system_state=json.dumps(self.context.state.to_dict(), ensure_ascii=False),
            recent_context=self.context.get_recent_context(5),
            inputs=perception_text,
        )

        if not self.llm.available:
            logger.warning("LLM unavailable, falling back to rule-based reasoning")
            return self._rule_based_fallback(perception_text)

        try:
            response = self.llm.chat(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=1024,
            )
            decision = self._parse_decision_json(response)
            self.context.add_event("reasoning", decision.reasoning[:200])
            return decision
        except Exception as exc:
            logger.warning(f"LLM reasoning failed: {exc}, using rule-based fallback")
            return self._rule_based_fallback(perception_text)

    def _parse_decision_json(self, raw_text: str) -> AgentDecision:
        """Extract JSON from LLM response (handles markdown code blocks)."""
        text = raw_text.strip()
        if "```" in text:
            start = text.find("```")
            end = text.rfind("```")
            if start != end:
                inner = text[start:end]
                first_newline = inner.find("\n")
                if first_newline >= 0:
                    text = inner[first_newline + 1:]

        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            import re
            match = re.search(r"\{[\s\S]*\}", text)
            if match:
                data = json.loads(match.group())
            else:
                raise ValueError(f"Cannot parse JSON from LLM response: {text[:200]}")

        cut_edges = []
        for edge in data.get("cut_edges", []):
            if isinstance(edge, (list, tuple)) and len(edge) >= 2:
                cut_edges.append((int(edge[0]), int(edge[1])))

        return AgentDecision(
            objective=data.get("objective", "economic"),
            cut_edges=cut_edges,
            tie_capacity_kw=float(data.get("tie_capacity_kw", 500.0)),
            soc_initial_override=data.get("soc_initial_override"),
            soc_final_override=data.get("soc_final_override"),
            reasoning=data.get("reasoning", ""),
            confidence=float(data.get("confidence", 0.5)),
        )

    def _rule_based_fallback(self, text: str) -> AgentDecision:
        """Simple keyword-based fallback when LLM is unavailable."""
        lower = text.lower()
        objective = "economic"
        cut_edges = [(5, 6), (6, 26)]

        if any(kw in text for kw in ["停电", "保供", "可靠", "医院", "应急"]):
            objective = "load_priority"
        elif any(kw in text for kw in ["低碳", "碳排", "绿色", "环保"]):
            objective = "low_carbon"

        if any(kw in text for kw in ["台风", "暴风", "风暴", "断线", "故障"]):
            cut_edges.append((7, 8))

        tie_kw = 500.0
        if "切断" in text or "隔离" in text:
            tie_kw = 200.0

        return AgentDecision(
            objective=objective,
            cut_edges=cut_edges,
            tie_capacity_kw=tie_kw,
            reasoning="Rule-based fallback: keywords detected in input.",
            confidence=0.3,
        )

    # ─── Stage 3: Execution (Call DP Engine) ─────────────────────────────

    def execute(self, decision: AgentDecision, write_files: bool = True) -> Dict[str, Any]:
        """
        Invoke the mathematical optimization engine with agent-determined parameters.
        This is where the DP solver does the heavy lifting.
        """
        kwargs = {
            "data_dir": self.data_dir,
            "objective": decision.objective,
            "cut_edges": decision.cut_edges if decision.cut_edges else None,
            "tie_capacity_kw": decision.tie_capacity_kw,
        }

        if write_files:
            result = write_multi_mg_decision_12h(**kwargs)
        else:
            result_tuple = build_multi_mg_decision_12h(**kwargs)
            if isinstance(result_tuple, tuple):
                result = result_tuple[0]
            else:
                result = result_tuple

        output = {
            "ok": result.ok,
            "message": result.message,
            "filenames": result.filenames if hasattr(result, "filenames") else [],
            "warnings": result.warnings if hasattr(result, "warnings") else [],
            "stats": result.stats if hasattr(result, "stats") else {},
        }

        self.context.add_event(
            "execution",
            f"objective={decision.objective}, ok={result.ok}, "
            f"stats={json.dumps(output.get('stats', {}), ensure_ascii=False)[:200]}",
        )
        return output

    # ─── Stage 4: Explanation (Results -> Human Report) ──────────────────

    def explain(self, decision: AgentDecision, execution_result: Dict[str, Any]) -> str:
        """
        Translate cold optimization statistics into a human-readable
        operational briefing using LLM.
        """
        stats = execution_result.get("stats", {})
        previous_objective = self.context.state.current_objective

        if not self.llm.available:
            return self._format_basic_report(decision, stats)

        prompt = EXPLANATION_PROMPT.format(
            reasoning=decision.reasoning,
            stats=json.dumps(stats, ensure_ascii=False, indent=2),
            previous_objective=previous_objective,
            new_objective=decision.objective,
        )

        try:
            explanation = self.llm.chat(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.4,
                max_tokens=512,
            )
            return explanation.strip()
        except Exception as exc:
            logger.warning(f"Explanation generation failed: {exc}")
            return self._format_basic_report(decision, stats)

    def _format_basic_report(self, decision: AgentDecision, stats: Dict) -> str:
        cost = stats.get("total_grid_cost_yuan", "N/A")
        peak = stats.get("pcc_peak_import_kw", "N/A")
        exchange = stats.get("total_exchange_kwh", "N/A")
        return (
            f"Dispatch updated: objective={decision.objective}, "
            f"cost={cost} CNY, peak_import={peak} kW, "
            f"inter-MG exchange={exchange} kWh. "
            f"Reasoning: {decision.reasoning}"
        )

    # ─── Full Pipeline ───────────────────────────────────────────────────

    def run(
        self,
        inputs: List[PerceptionInput],
        write_files: bool = True,
    ) -> AgentReport:
        """
        Execute the full agent pipeline:
          perceive -> reason -> execute -> explain

        Returns an AgentReport with the decision, results, and explanation.
        """
        t0 = time.time()

        # 1. Perceive
        perception_text = self.perceive(inputs)

        # 2. Reason
        decision = self.reason(perception_text)

        # 3. Execute
        execution_result = self.execute(decision, write_files=write_files)

        # 4. Explain
        explanation = ""
        if execution_result["ok"]:
            explanation = self.explain(decision, execution_result)
            self.context.update_state(current_objective=decision.objective)

        elapsed = time.time() - t0

        return AgentReport(
            ok=execution_result["ok"],
            decision=decision,
            execution_result=execution_result,
            explanation=explanation,
            warnings=execution_result.get("warnings", []),
            elapsed_seconds=round(elapsed, 2),
        )

    # ─── Convenience: Single text command ────────────────────────────────

    def dispatch(self, command: str, **extra_inputs: str) -> AgentReport:
        """
        Shortcut for the most common use case: operator issues a text command.

        Example:
            agent.dispatch(
                "Typhoon incoming, prioritize hospital power supply",
                image_description="Satellite shows category 5 typhoon 4h away",
            )
        """
        inputs = [
            PerceptionInput(
                text=command,
                image_description=extra_inputs.get("image_description", ""),
                pdf_summary=extra_inputs.get("pdf_summary", ""),
                sensor_data=extra_inputs.get("sensor_data", ""),
                source="operator",
            )
        ]
        return self.run(inputs)


# ─────────────────────────────────────────────────────────────────────────────
# Demo Script
# ─────────────────────────────────────────────────────────────────────────────


def demo_typhoon_scenario():
    """
    Demo: Pre-typhoon emergency dispatch.

    Scenario: A typhoon is approaching. The operator commands the system to
    switch from economic mode to load-priority mode, maximize battery SOC,
    and isolate vulnerable feeder segments.
    """
    print("=" * 70)
    print("  Cognitive Energy Agent — Typhoon Emergency Dispatch Demo")
    print("=" * 70)

    llm = LLMClient()
    context = EnergyAgentContextManager()
    context.update_state(weather="clear", grid_status="normal", current_objective="economic")
    context.add_event("routine", "System running in economic mode, all feeders normal.")

    agent = CognitiveEnergyAgent(llm_client=llm, context=context)

    # Multimodal inputs
    inputs = [
        PerceptionInput(
            text="台风要来了，园区里的医院（MG-B）绝对不能停电，成本无所谓，尽量多囤点电，把和外部不太稳的线路先切断。",
            source="dispatcher_voice",
        ),
        PerceptionInput(
            image_description="卫星云图显示强台风红色预警，预计4小时后风速达到12级，影响区域覆盖整个园区北部馈线。",
            source="weather_satellite",
        ),
        PerceptionInput(
            pdf_summary="本地电网公司紧急通知：受台风影响，区域可能面临断电风险，请备用电源做好准备，建议将储能充至最高水平。",
            source="grid_company_pdf",
        ),
    ]

    print("\n[1/4] Perception — Ingesting multimodal inputs...")
    for inp in inputs:
        if inp.text:
            print(f"  Voice: {inp.text[:60]}...")
        if inp.image_description:
            print(f"  Image: {inp.image_description[:60]}...")
        if inp.pdf_summary:
            print(f"  PDF:   {inp.pdf_summary[:60]}...")

    print("\n[2/4] Reasoning — LLM mapping intent to parameters...")
    report = agent.run(inputs, write_files=False)

    print(f"\n  Objective:      {report.decision.objective}")
    print(f"  Cut Edges:      {report.decision.cut_edges}")
    print(f"  Tie Capacity:   {report.decision.tie_capacity_kw} kW")
    print(f"  SOC Override:   initial={report.decision.soc_initial_override}, final={report.decision.soc_final_override}")
    print(f"  Confidence:     {report.decision.confidence:.0%}")
    print(f"  Reasoning:      {report.decision.reasoning}")

    print(f"\n[3/4] Execution — DP engine result: {'OK' if report.ok else 'FAILED'}")
    if report.execution_result:
        stats = report.execution_result.get("stats", {})
        if stats:
            print(f"  Total Cost:     {stats.get('total_grid_cost_yuan', 'N/A')} CNY")
            print(f"  PCC Peak:       {stats.get('pcc_peak_import_kw', 'N/A')} kW")
            print(f"  Exchange:       {stats.get('total_exchange_kwh', 'N/A')} kWh")
            print(f"  Microgrids:     {stats.get('microgrids', 'N/A')}")

    print(f"\n[4/4] Explanation — Agent briefing for dispatcher:")
    print(f"  {report.explanation}")
    print(f"\n  (Elapsed: {report.elapsed_seconds}s)")
    print("=" * 70)

    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    demo_typhoon_scenario()
