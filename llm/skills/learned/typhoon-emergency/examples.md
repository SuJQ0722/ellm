---
name: typhoon-emergency-examples
description: 台风应急技能的历史成功案例记录
---

## 案例 1：2026-05-06 强台风红色预警

### 场景描述
台风红色预警来袭，园区医院绝对不能停电，成本无所谓，尽量多囤点电，
把和外部不太稳的线路先切断。卫星云图显示强台风，4小时后风速12级。

### 系统状态
- weather: typhoon
- alert_level: red
- grid_status: normal → emergency
- current_soc: 48%

### 决策输出
```json
{
  "objective": "load_priority",
  "cut_edges": [[5, 6], [6, 26]],
  "tie_capacity_kw": 300.0,
  "soc_final_override_ratio": 1.0,
  "confidence": 0.98,
  "reasoning": "台风预警时切换负荷优先，储能充满以备应急，降低联络线容量隔离风险。"
}
```

### 执行结果
- 总成本: 4734.46 元（成本上升但保供成功）
- PCC 峰值: 401.43 kW（较默认策略下降 20.4%）
- 约束违反: 0
- 评价: **成功** — 医院全程无中断，储能在孤岛时段提供 6 小时备用

---

## 案例 2：2026-05-12 台风复发

### 场景描述
台风又来了，强台风预警，必须保障医院供电，切断不稳定线路。

### 决策输出
```json
{
  "objective": "load_priority",
  "cut_edges": [[5, 6], [6, 26]],
  "tie_capacity_kw": 250.0,
  "soc_final_override_ratio": 1.0,
  "confidence": 0.98,
  "reasoning": "参考历史台风经验，直接采用保供策略，进一步降低联络线容量至250kW增强隔离。"
}
```

### 执行结果
- 总成本: 4890.12 元
- PCC 峰值: 388.65 kW
- 约束违反: 0
- 评价: **成功** — 联络线容量进一步收紧，隔离效果更好
