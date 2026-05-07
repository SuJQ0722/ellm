"""
SkillManager — Load, save, match, apply, and learn decision skills.

A Skill is a reusable decision pattern extracted from a successful past event.
When a new situation matches a skill's trigger keywords + conditions,
the skill can be applied directly (bypassing LLM) or used as a reference.
"""

import json
import time
import uuid
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


SKILLS_DIR = Path(__file__).resolve().parent / "learned"


@dataclass
class Skill:
    id: str = ""
    name: str = ""
    trigger_keywords: List[str] = field(default_factory=list)
    condition: Dict[str, List[str]] = field(default_factory=dict)
    action: Dict[str, Any] = field(default_factory=dict)
    reasoning: str = ""
    source_event: str = ""
    success_count: int = 0
    created_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Skill":
        return cls(
            id=data.get("id", ""),
            name=data.get("name", ""),
            trigger_keywords=data.get("trigger_keywords", []),
            condition=data.get("condition", {}),
            action=data.get("action", {}),
            reasoning=data.get("reasoning", ""),
            source_event=data.get("source_event", ""),
            success_count=data.get("success_count", 0),
            created_at=data.get("created_at", ""),
        )


class SkillManager:
    """Manages the lifecycle of decision skills: load, match, apply, learn, save."""

    def __init__(self, skills_dir: Optional[str] = None):
        self.skills_dir = Path(skills_dir) if skills_dir else SKILLS_DIR
        self.skills_dir.mkdir(parents=True, exist_ok=True)
        self.skills: List[Skill] = []
        self.load_skills()

    def load_skills(self) -> List[Skill]:
        self.skills = []
        for f in sorted(self.skills_dir.glob("*.json")):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                self.skills.append(Skill.from_dict(data))
            except (json.JSONDecodeError, KeyError):
                continue
        return self.skills

    def save_skill(self, skill: Skill) -> str:
        if not skill.id:
            skill.id = f"skill_{uuid.uuid4().hex[:8]}"
        if not skill.created_at:
            skill.created_at = time.strftime("%Y-%m-%dT%H:%M:%S")

        path = self.skills_dir / f"{skill.id}.json"
        path.write_text(
            json.dumps(skill.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        if skill not in self.skills:
            existing = [s for s in self.skills if s.id == skill.id]
            if existing:
                self.skills[self.skills.index(existing[0])] = skill
            else:
                self.skills.append(skill)

        return str(path)

    def match(
        self,
        perception_text: str,
        system_state: Optional[Dict[str, str]] = None,
    ) -> List[Tuple[Skill, float]]:
        """
        Match skills against current perception text and system state.
        Returns list of (skill, score) sorted by relevance.
        Score: 0.0-1.0 based on keyword hits + condition matches.
        """
        results: List[Tuple[Skill, float]] = []

        for skill in self.skills:
            score = self._compute_match_score(skill, perception_text, system_state)
            if score > 0.0:
                results.append((skill, score))

        results.sort(key=lambda x: -x[1])
        return results

    def _compute_match_score(
        self,
        skill: Skill,
        text: str,
        state: Optional[Dict[str, str]],
    ) -> float:
        if not skill.trigger_keywords:
            return 0.0

        keyword_hits = sum(1 for kw in skill.trigger_keywords if kw in text)
        keyword_score = keyword_hits / len(skill.trigger_keywords)

        if keyword_score == 0.0:
            return 0.0

        condition_score = 1.0
        if skill.condition and state:
            cond_total = len(skill.condition)
            cond_hits = 0
            for field_name, valid_values in skill.condition.items():
                current_val = state.get(field_name, "")
                if current_val in valid_values:
                    cond_hits += 1
            condition_score = cond_hits / max(1, cond_total)

        final = 0.6 * keyword_score + 0.4 * condition_score
        return round(final, 3)

    def apply(self, skill: Skill, capacity_kwh: float = 1600.0) -> Dict[str, Any]:
        """
        Convert a skill's action template into concrete decision parameters.
        Resolves relative values (e.g., soc_final_override_ratio) to absolutes.
        """
        action = skill.action.copy()
        decision = {
            "objective": action.get("objective", "economic"),
            "cut_edges": action.get("cut_edges", [[5, 6], [6, 26]]),
            "tie_capacity_kw": action.get("tie_capacity_kw", 500.0),
            "soc_initial_override": None,
            "soc_final_override": None,
            "confidence": min(0.95, 0.7 + skill.success_count * 0.05),
            "reasoning": f"[Skill Applied: {skill.name}] {skill.reasoning}",
        }

        if "soc_final_override_ratio" in action:
            decision["soc_final_override"] = action["soc_final_override_ratio"] * capacity_kwh
        if "soc_initial_override_ratio" in action:
            decision["soc_initial_override"] = action["soc_initial_override_ratio"] * capacity_kwh

        skill.success_count += 1
        return decision

    def learn(
        self,
        event_context: str,
        decision: Dict[str, Any],
        outcome: Dict[str, Any],
        event_id: str = "",
    ) -> Optional[Skill]:
        """
        Extract a new skill from a successful decision event.
        Only learns if outcome indicates success (ok=True, reasonable cost).
        """
        if not outcome.get("ok", False):
            return None

        keywords = self._extract_keywords(event_context)
        if not keywords:
            return None

        condition = self._infer_condition(event_context)

        action = {}
        if "objective" in decision:
            action["objective"] = decision["objective"]
        if "cut_edges" in decision:
            action["cut_edges"] = decision["cut_edges"]
        if "tie_capacity_kw" in decision:
            action["tie_capacity_kw"] = decision["tie_capacity_kw"]
        if decision.get("soc_final_override") is not None:
            capacity = decision.get("capacity_kwh", 1600.0)
            action["soc_final_override_ratio"] = decision["soc_final_override"] / capacity

        skill = Skill(
            id=f"skill_{uuid.uuid4().hex[:8]}",
            name=self._generate_name(keywords, decision.get("objective", "economic")),
            trigger_keywords=keywords,
            condition=condition,
            action=action,
            reasoning=decision.get("reasoning", "Learned from successful event."),
            source_event=event_id or f"event_{time.strftime('%Y%m%d_%H%M%S')}",
            success_count=1,
            created_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        )

        return skill

    def _extract_keywords(self, text: str) -> List[str]:
        keyword_pool = [
            "台风", "暴风", "强风", "typhoon",
            "停电", "保供", "医院", "应急",
            "低碳", "碳排", "绿色", "环保",
            "故障", "断线", "跳闸", "隔离",
            "电价", "涨价", "峰价", "谷价",
            "云层", "阴天", "遮挡", "光伏下降",
            "暴雪", "冰灾", "寒潮",
            "切断", "孤岛", "解列",
        ]
        found = [kw for kw in keyword_pool if kw in text]
        return found

    def _infer_condition(self, text: str) -> Dict[str, List[str]]:
        condition: Dict[str, List[str]] = {}

        if any(kw in text for kw in ["台风", "暴风", "storm", "typhoon", "暴雪"]):
            condition["weather"] = ["storm", "typhoon"]
        if any(kw in text for kw in ["红色预警", "orange", "red"]):
            condition["alert_level"] = ["orange", "red"]
        if any(kw in text for kw in ["故障", "断线", "跳闸"]):
            condition["grid_status"] = ["stressed", "emergency"]
        if any(kw in text for kw in ["停电", "保供", "应急"]):
            condition["grid_status"] = condition.get("grid_status", []) + ["emergency"]

        return condition

    def _generate_name(self, keywords: List[str], objective: str) -> str:
        obj_names = {
            "economic": "Economic Optimization",
            "low_carbon": "Low Carbon",
            "load_priority": "Load Priority",
        }
        obj_str = obj_names.get(objective, objective)
        kw_sample = keywords[:3]
        return f"{obj_str} — {'|'.join(kw_sample)}"

    def get_skill_summary(self) -> str:
        if not self.skills:
            return "No learned skills."
        lines = []
        for s in self.skills:
            lines.append(
                f"  [{s.id}] {s.name} (used {s.success_count}x, "
                f"keywords: {s.trigger_keywords[:3]})"
            )
        return f"Learned Skills ({len(self.skills)}):\n" + "\n".join(lines)
