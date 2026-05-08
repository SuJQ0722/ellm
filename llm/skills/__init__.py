"""
Skill System — Reusable decision patterns learned from past experiences.

Skills are structured past-experience records that, when matched to a new situation,
get injected into the LLM prompt as contextual few-shot examples. The LLM still
performs reasoning and produces the final decision — skills enrich its context,
they do not bypass it.
"""

from llm.skills.skill_manager import Skill, SkillManager

__all__ = ["Skill", "SkillManager"]
