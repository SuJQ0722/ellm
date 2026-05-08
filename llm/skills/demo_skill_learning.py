"""
Demo: Skill Learning & Prompt Injection (Markdown-based)

Shows the correct skill lifecycle:
  1. Agent handles typhoon → success → learn_skill() creates SKILL.md
  2. Same scenario again → skill matched → SKILL.md content injected into LLM prompt
  3. LLM reasons WITH the skill context and produces its decision
  4. Similar scenario (blizzard) → partial match, skill still injected as reference

Skills are stored as directories: learned/skill-name/SKILL.md + examples.md

Usage:
    python llm/skills/demo_skill_learning.py
"""

import sys
import tempfile
import shutil
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from llm.skills.skill_manager import SkillManager


def demo():
    print("=" * 70)
    print("  Skill Learning & Prompt Injection Demo (Markdown-based)")
    print("=" * 70)

    tmp_dir = tempfile.mkdtemp(prefix="skills_demo_")
    manager = SkillManager(skills_dir=tmp_dir)
    print(f"\n[Setup] Skills directory: {tmp_dir}")
    print(f"[Setup] Loaded skills: {len(manager.skills)}")

    # ─── Phase 1: First encounter — No skill exists ─────────────────────
    print("\n" + "─" * 70)
    print("  Phase 1: First Typhoon → LLM decides from scratch, then learns skill")
    print("─" * 70)

    event_context = (
        "台风红色预警来袭，园区医院绝对不能停电，成本无所谓，"
        "尽量多囤点电，把和外部不太稳的线路先切断。"
    )

    matches_1 = manager.match(event_context)
    prompt_1 = manager.format_as_prompt(matches_1)
    print(f"\n  Event: {event_context[:50]}...")
    print(f"  Matched skills: {len(matches_1)} (none yet)")
    print(f"  Prompt injection: (empty — LLM reasons from scratch)")

    # After successful decision, learn a skill
    skill_path = manager.learn_skill(
        name="typhoon-emergency",
        description="台风等极端天气预警场景下的应急保供决策技能",
        trigger_keywords=["台风", "停电", "医院", "保供", "切断", "红色预警"],
        conditions={"weather": ["storm", "typhoon"], "alert_level": ["orange", "red"]},
        skill_body="""\
## 使用场景

当感知阶段识别到台风橙色/红色预警，或用户指令包含"保供""停电""医院"等关键词时加载。

## 历史决策模式

| 参数 | 推荐值 | 说明 |
|------|--------|------|
| objective | load_priority | 切换为负荷优先模式 |
| cut_edges | [[5,6], [6,26]] | 切断脆弱联络线 |
| tie_capacity_kw | 250~300 | 降低联络线容量隔离风险 |
| soc_final_override_ratio | 0.9~1.0 | 储能充满备用 |

## 推理要点

1. 安全优先于经济，确保关键负荷不间断供电
2. 提前切断可能受损的联络线，防止故障扩散
3. 储能预充至高位，作为孤岛运行的电量储备
""",
        examples_body="""\
## 案例 1：2026-05-06 强台风红色预警

**场景**: 台风红色预警，医院保供，切断不稳定线路
**决策**: objective=load_priority, cut_edges=[[5,6],[6,26]], tie=300kW, SOC=100%
**结果**: 成功 — 成本 4734 元，PCC 峰值 401kW，医院全程无中断
""",
    )

    print(f"\n  -> Skill learned and saved:")
    print(f"    Path: {skill_path}/")
    print(f"    Files: SKILL.md, examples.md")

    # ─── Phase 2: Same scenario — Skill injected ────────────────────────
    print("\n" + "─" * 70)
    print("  Phase 2: Same Scenario → Skill loaded & injected into LLM prompt")
    print("─" * 70)

    event_2 = "台风又来了，强台风预警，必须保障医院供电，切断不稳定线路。"
    state_2 = {"weather": "typhoon", "alert_level": "red"}

    print(f"\n  New event: {event_2}")
    matches_2 = manager.match(event_2, state_2)
    print(f"  Matched skills: {len(matches_2)}")

    if matches_2:
        best, score = matches_2[0]
        print(f"    Best: {best.name} (score={score:.3f})")

        prompt_2 = manager.format_as_prompt(matches_2)
        print(f"\n  -> Injected into LLM prompt ({len(prompt_2)} chars):")
        print("  " + "-" * 50)
        for line in prompt_2.split("\n")[:20]:
            print(f"  | {line}")
        print("  | ...")
        print("  " + "-" * 50)
        print(f"\n  LLM reads this context, then reasons independently.")

    # ─── Phase 3: Blizzard — Partial match ───────────────────────────────
    print("\n" + "─" * 70)
    print("  Phase 3: Blizzard (new scenario) → Partial match, LLM adapts")
    print("─" * 70)

    event_3 = "暴风雪预警，积雪可能导致停电，医院保供应急，光伏大幅下降。"
    state_3 = {"weather": "storm", "alert_level": "orange"}

    print(f"\n  New event: {event_3}")
    matches_3 = manager.match(event_3, state_3)
    print(f"  Matched skills: {len(matches_3)}")

    if matches_3:
        best3, score3 = matches_3[0]
        print(f"    Best: {best3.name} (score={score3:.3f}, partial)")
        print(f"    LLM sees 60% match → adapts strategy (SOC 80%, fewer cuts)")
    else:
        print("    No match — LLM reasons from scratch")

    # ─── Summary ─────────────────────────────────────────────────────────
    print("\n" + "─" * 70)
    print("  Skill Directory Structure:")
    print("─" * 70)
    print(f"""
  {tmp_dir}/typhoon-emergency/
  ├── SKILL.md       # Trigger conditions + decision pattern (loaded into prompt)
  └── examples.md    # Past successful cases (loaded as few-shot context)

  Flow: match() → format_as_prompt() → inject into LLM → LLM reasons → decide
""")

    print(f"{manager.get_skill_summary()}")

    shutil.rmtree(tmp_dir, ignore_errors=True)
    print("\n" + "=" * 70)
    print("  Demo complete.")
    print("=" * 70)


if __name__ == "__main__":
    demo()
