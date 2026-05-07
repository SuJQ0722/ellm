"""
Skill System — Reusable decision patterns learned from past experiences.

Skills are structured decision templates that can be matched against new situations
via keyword + condition matching, bypassing the LLM for known scenarios.
"""

from llm.skills.skill_manager import Skill, SkillManager

__all__ = ["Skill", "SkillManager"]
