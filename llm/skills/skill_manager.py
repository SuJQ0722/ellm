"""
SkillManager — Load, match, and inject Markdown-based decision skills into LLM prompts.

A Skill is a directory under `learned/` containing:
  skill-name/
  ├── SKILL.md       # Main description with YAML frontmatter (loaded on trigger)
  ├── examples.md    # Past successful cases (loaded as few-shot context)
  └── (optional)     # reference.md, scripts/, etc.

When a new situation matches a skill's trigger_keywords + conditions,
the SKILL.md (and optionally examples.md) content is injected into the LLM
reasoning prompt as contextual experience. The LLM still reasons independently.
"""

import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

SKILLS_DIR = Path(__file__).resolve().parent / "learned"


@dataclass
class Skill:
    id: str = ""
    name: str = ""
    description: str = ""
    trigger_keywords: List[str] = field(default_factory=list)
    conditions: Dict[str, List[str]] = field(default_factory=dict)
    skill_content: str = ""
    examples_content: str = ""
    path: str = ""
    success_count: int = 0

    @property
    def has_examples(self) -> bool:
        return bool(self.examples_content.strip())


def _parse_frontmatter(text: str) -> Tuple[Dict[str, Any], str]:
    """Parse YAML frontmatter from Markdown text."""
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)", text, re.DOTALL)
    if not match:
        return {}, text
    try:
        meta = yaml.safe_load(match.group(1)) or {}
    except Exception:
        meta = {}
    body = match.group(2)
    return meta, body


class SkillManager:
    """Manages Markdown-based decision skills: load, match, format for LLM injection."""

    def __init__(self, skills_dir: Optional[str] = None):
        self.skills_dir = Path(skills_dir) if skills_dir else SKILLS_DIR
        self.skills_dir.mkdir(parents=True, exist_ok=True)
        self.skills: List[Skill] = []
        self.load_skills()

    def load_skills(self) -> List[Skill]:
        """Scan learned/ directory for skill folders containing SKILL.md."""
        self.skills = []
        if not self.skills_dir.exists():
            return self.skills

        for skill_dir in sorted(self.skills_dir.iterdir()):
            if not skill_dir.is_dir():
                continue
            skill_md = skill_dir / "SKILL.md"
            if not skill_md.exists():
                continue

            raw = skill_md.read_text(encoding="utf-8")
            meta, body = _parse_frontmatter(raw)

            examples_content = ""
            examples_md = skill_dir / "examples.md"
            if examples_md.exists():
                _, examples_body = _parse_frontmatter(
                    examples_md.read_text(encoding="utf-8")
                )
                examples_content = examples_body.strip()

            skill = Skill(
                id=meta.get("name", skill_dir.name),
                name=meta.get("name", skill_dir.name),
                description=meta.get("description", ""),
                trigger_keywords=meta.get("trigger_keywords", []),
                conditions=meta.get("conditions", {}),
                skill_content=body.strip(),
                examples_content=examples_content,
                path=str(skill_dir),
                success_count=0,
            )
            self.skills.append(skill)

        return self.skills

    def match(
        self,
        perception_text: str,
        system_state: Optional[Dict[str, str]] = None,
    ) -> List[Tuple[Skill, float]]:
        """
        Match skills against current perception text and system state.
        Returns list of (skill, score) sorted by relevance.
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
        if skill.conditions and state:
            cond_total = len(skill.conditions)
            cond_hits = 0
            for field_name, valid_values in skill.conditions.items():
                current_val = state.get(field_name, "")
                if current_val in valid_values:
                    cond_hits += 1
            condition_score = cond_hits / max(1, cond_total)

        final = 0.6 * keyword_score + 0.4 * condition_score
        return round(final, 3)

    def format_as_prompt(
        self,
        matched_skills: List[Tuple[Skill, float]],
        max_skills: int = 3,
        include_examples: bool = True,
    ) -> str:
        """
        Format matched skills as prompt context for LLM injection.

        Loads SKILL.md content (and optionally examples.md) and formats them
        as contextual experience blocks to be prepended to the LLM reasoning prompt.
        """
        if not matched_skills:
            return ""

        top_skills = matched_skills[:max_skills]
        sections: List[str] = [
            "# 历史经验参考（以下为过去类似场景的技能记录，供推理参考）\n"
        ]

        for i, (skill, score) in enumerate(top_skills, 1):
            sections.append(f"## 技能 {i}: {skill.name}（相关度: {score:.0%}）")
            sections.append(f"> {skill.description}\n")
            sections.append(skill.skill_content)

            if include_examples and skill.has_examples:
                sections.append("\n### 历史案例")
                sections.append(skill.examples_content)

            sections.append("")

        sections.append(
            "---\n"
            "请参考以上技能经验，结合当前实际情况进行独立推理，"
            "给出你认为最优的决策方案。历史经验仅供参考，"
            "如果当前情况与历史场景存在差异，请根据实际情况调整。\n"
        )

        return "\n".join(sections)

    def learn_skill(
        self,
        name: str,
        description: str,
        trigger_keywords: List[str],
        conditions: Dict[str, List[str]],
        skill_body: str,
        examples_body: str = "",
    ) -> str:
        """
        Create a new skill directory with SKILL.md (and optionally examples.md).
        Returns the path to the created skill directory.
        """
        skill_dir = self.skills_dir / name
        skill_dir.mkdir(parents=True, exist_ok=True)

        # Build SKILL.md with YAML frontmatter
        frontmatter = {
            "name": name,
            "description": description,
            "trigger_keywords": trigger_keywords,
            "conditions": conditions,
        }
        skill_md_content = "---\n"
        skill_md_content += yaml.dump(
            frontmatter, allow_unicode=True, default_flow_style=False
        )
        skill_md_content += "---\n\n"
        skill_md_content += skill_body

        (skill_dir / "SKILL.md").write_text(skill_md_content, encoding="utf-8")

        # Write examples.md if provided
        if examples_body:
            examples_frontmatter = f"---\nname: {name}-examples\ndescription: {name} 历史案例\n---\n\n"
            (skill_dir / "examples.md").write_text(
                examples_frontmatter + examples_body, encoding="utf-8"
            )

        # Reload
        self.load_skills()
        return str(skill_dir)

    def get_skill_summary(self) -> str:
        if not self.skills:
            return "No learned skills."
        lines = []
        for s in self.skills:
            lines.append(
                f"  [{s.id}] {s.description[:50]}... "
                f"(keywords: {s.trigger_keywords[:3]})"
            )
        return f"Learned Skills ({len(self.skills)}):\n" + "\n".join(lines)
