"""
Demo: Skill Learning & Reuse

Shows:
  1. Agent handles typhoon → success → learn() extracts skill
  2. Same scenario again → skill fires directly (no LLM needed)
  3. Similar scenario (暴风雪) → partial match, skill used as reference

Usage:
    python llm/skills/demo_skill_learning.py
"""

import sys
import tempfile
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from llm.skills.skill_manager import Skill, SkillManager


def demo():
    print("=" * 70)
    print("  Skill Learning & Reuse Demo")
    print("=" * 70)

    # Use a temp directory for skills so we don't pollute the repo
    tmp_dir = tempfile.mkdtemp(prefix="skills_demo_")
    manager = SkillManager(skills_dir=tmp_dir)
    print(f"\n[Setup] Skills directory: {tmp_dir}")
    print(f"[Setup] Loaded skills: {len(manager.skills)}")

    # ─── Phase 1: First encounter — Agent handles typhoon ────────────────
    print("\n" + "─" * 70)
    print("  Phase 1: First Typhoon Event → Agent decides + learns skill")
    print("─" * 70)

    event_context = (
        "台风红色预警来袭，园区医院绝对不能停电，成本无所谓，"
        "尽量多囤点电，把和外部不太稳的线路先切断。"
        "卫星云图显示强台风，4小时后风速12级。"
    )

    # Simulate the agent's decision (this would normally come from LLM)
    decision_made = {
        "objective": "load_priority",
        "cut_edges": [[5, 6], [6, 26]],
        "tie_capacity_kw": 300.0,
        "soc_final_override": 1600.0,  # 100% of 1600 kWh
        "capacity_kwh": 1600.0,
        "confidence": 0.98,
        "reasoning": "台风预警时切换负荷优先，储能充满以备应急，降低联络线容量隔离风险。",
    }

    # Simulate successful outcome
    outcome = {
        "ok": True,
        "stats": {
            "total_grid_cost_yuan": 4734.46,
            "pcc_peak_import_kw": 964.22,
            "total_exchange_kwh": 1971.71,
        },
    }

    print(f"\n  Event: {event_context[:60]}...")
    print(f"  Decision: objective={decision_made['objective']}, "
          f"soc_final={decision_made['soc_final_override']} kWh")
    print(f"  Outcome: ok={outcome['ok']}, cost={outcome['stats']['total_grid_cost_yuan']} CNY")

    # Learn skill from this event
    new_skill = manager.learn(
        event_context=event_context,
        decision=decision_made,
        outcome=outcome,
        event_id="typhoon_emergency_2026-05-06",
    )

    if new_skill:
        saved_path = manager.save_skill(new_skill)
        print(f"\n  ✓ Skill learned and saved:")
        print(f"    ID: {new_skill.id}")
        print(f"    Name: {new_skill.name}")
        print(f"    Keywords: {new_skill.trigger_keywords}")
        print(f"    Condition: {new_skill.condition}")
        print(f"    Action: {new_skill.action}")
        print(f"    Path: {saved_path}")
    else:
        print("  ✗ Failed to learn skill (unexpected)")
        return

    # ─── Phase 2: Same scenario — Skill fires directly ──────────────────
    print("\n" + "─" * 70)
    print("  Phase 2: Same Scenario Again → Skill matches directly")
    print("─" * 70)

    new_event = "台风又来了，强台风预警，必须保障医院供电，切断不稳定线路。"
    system_state = {
        "weather": "typhoon",
        "grid_status": "normal",
        "alert_level": "red",
        "current_objective": "economic",
    }

    print(f"\n  New event: {new_event}")
    print(f"  System state: {system_state}")

    matches = manager.match(new_event, system_state)
    print(f"\n  Matches found: {len(matches)}")

    if matches:
        best_skill, score = matches[0]
        print(f"    Best match: {best_skill.name} (score={score:.3f})")

        if score >= 0.5:
            applied = manager.apply(best_skill, capacity_kwh=1600.0)
            print(f"\n  ✓ Skill applied directly (no LLM needed):")
            print(f"    Objective: {applied['objective']}")
            print(f"    SOC Final: {applied['soc_final_override']} kWh")
            print(f"    Tie Capacity: {applied['tie_capacity_kw']} kW")
            print(f"    Confidence: {applied['confidence']:.2f}")
            print(f"    Reasoning: {applied['reasoning'][:80]}...")
        else:
            print(f"    Score too low ({score:.3f} < 0.5), would use as LLM reference")

    # ─── Phase 3: Similar scenario — Partial match ───────────────────────
    print("\n" + "─" * 70)
    print("  Phase 3: Similar Scenario (Blizzard) → Partial Match")
    print("─" * 70)

    similar_event = "暴风雪预警，积雪可能压断线路，注意保供，光伏出力会大幅下降。"
    system_state_2 = {
        "weather": "storm",
        "grid_status": "stressed",
        "alert_level": "orange",
        "current_objective": "economic",
    }

    print(f"\n  New event: {similar_event}")
    print(f"  System state: {system_state_2}")

    matches_2 = manager.match(similar_event, system_state_2)
    print(f"\n  Matches found: {len(matches_2)}")

    if matches_2:
        best_skill_2, score_2 = matches_2[0]
        print(f"    Best match: {best_skill_2.name} (score={score_2:.3f})")

        if score_2 >= 0.5:
            applied_2 = manager.apply(best_skill_2, capacity_kwh=1600.0)
            print(f"\n  ✓ Skill applicable (score >= 0.5):")
            print(f"    Objective: {applied_2['objective']}")
            print(f"    Reasoning: {applied_2['reasoning'][:80]}...")
        elif score_2 >= 0.3:
            print(f"\n  ~ Partial match (0.3 <= score < 0.5):")
            print(f"    Would include as few-shot example in LLM prompt")
            print(f"    Reference action: {best_skill_2.action}")
        else:
            print(f"    Score too low, skill not relevant")
    else:
        print("    No matching skills found")

    # ─── Summary ─────────────────────────────────────────────────────────
    print("\n" + "─" * 70)
    print("  Summary")
    print("─" * 70)
    print(f"\n{manager.get_skill_summary()}")

    # Reload from disk to verify persistence
    manager2 = SkillManager(skills_dir=tmp_dir)
    print(f"\n  Persistence check: reloaded {len(manager2.skills)} skill(s) from disk ✓")

    # Cleanup
    import shutil
    shutil.rmtree(tmp_dir, ignore_errors=True)

    print("\n" + "=" * 70)
    print("  Demo complete.")
    print("=" * 70)


if __name__ == "__main__":
    demo()
