# H1b：干预机会、交叉与有效分母

仅使用既有历史；本分析未新增仿真、前向或训练。逐场身份及轨迹保留私有。

不同逻辑单元可能共用同一物理分支。所有判定保留原代表，any-cell 仅描述。未派发、自然成功和技术缺失均不并入失败。

```json
{
  "initial_5": {
    "Q": 12,
    "F": 33,
    "other": 1
  },
  "G1_cells": {
    "Q": 35,
    "not_dispatched": 52,
    "F": 95,
    "other": 2
  },
  "G1_cross": [
    {
      "outcomes": [
        "F",
        "F",
        "F",
        "F"
      ],
      "n": 16
    },
    {
      "outcomes": [
        "F",
        "F",
        "F",
        "Q"
      ],
      "n": 4
    },
    {
      "outcomes": [
        "F",
        "F",
        "Q",
        "not_dispatched"
      ],
      "n": 3
    },
    {
      "outcomes": [
        "F",
        "Q",
        "F",
        "not_dispatched"
      ],
      "n": 3
    },
    {
      "outcomes": [
        "F",
        "Q",
        "Q",
        "not_dispatched"
      ],
      "n": 6
    },
    {
      "outcomes": [
        "F",
        "other",
        "Q",
        "not_dispatched"
      ],
      "n": 1
    },
    {
      "outcomes": [
        "Q",
        "not_dispatched",
        "not_dispatched",
        "not_dispatched"
      ],
      "n": 12
    },
    {
      "outcomes": [
        "other",
        "not_dispatched",
        "not_dispatched",
        "not_dispatched"
      ],
      "n": 1
    }
  ],
  "first_failure_logical_sets": {
    "both": 6,
    "duration_only": 4,
    "time_only": 3,
    "other_or_all_fail": 16,
    "both_fail_alternate_long_Q": 4
  },
  "representatives": {
    "S": 29,
    "no_repeat": 10,
    "R": 5,
    "structure": 1,
    "other": 1
  },
  "timing_representatives": 13,
  "duration_representatives": 8,
  "overlap": 4,
  "timing_strong_original_both_F_then_alt_Q": 7,
  "G2_attempted_cases": 15,
  "G2_no_window": 1,
  "G2_cells": [
    {
      "actor": "XX",
      "window": 45,
      "outcome": "F",
      "full": true,
      "n": 1
    },
    {
      "actor": "XY",
      "window": 45,
      "outcome": "F",
      "full": true,
      "n": 1
    },
    {
      "actor": "XX",
      "window": 30,
      "outcome": "F",
      "full": true,
      "n": 2
    },
    {
      "actor": "XY",
      "window": 30,
      "outcome": "Q",
      "full": true,
      "n": 1
    },
    {
      "actor": "XX",
      "window": 10,
      "outcome": "F",
      "full": true,
      "n": 3
    },
    {
      "actor": "XY",
      "window": 10,
      "outcome": "F",
      "full": true,
      "n": 4
    },
    {
      "actor": "XX",
      "window": 5,
      "outcome": "F",
      "full": true,
      "n": 5
    },
    {
      "actor": "XY",
      "window": 5,
      "outcome": "Q",
      "full": true,
      "n": 1
    },
    {
      "actor": "XX",
      "window": 40,
      "outcome": "F",
      "full": true,
      "n": 2
    },
    {
      "actor": "XY",
      "window": 40,
      "outcome": "F",
      "full": true,
      "n": 2
    },
    {
      "actor": "XX",
      "window": 25,
      "outcome": "F",
      "full": true,
      "n": 1
    },
    {
      "actor": "XY",
      "window": 25,
      "outcome": "F",
      "full": true,
      "n": 1
    },
    {
      "actor": "XX",
      "window": 10,
      "outcome": "Q",
      "full": true,
      "n": 1
    },
    {
      "actor": "XX",
      "window": 5,
      "outcome": "Q",
      "full": true,
      "n": 2
    },
    {
      "actor": "XY",
      "window": 5,
      "outcome": "F",
      "full": true,
      "n": 6
    },
    {
      "actor": "XX",
      "window": 35,
      "outcome": "Q",
      "full": true,
      "n": 1
    },
    {
      "actor": "XY",
      "window": 35,
      "outcome": "F",
      "full": true,
      "n": 2
    },
    {
      "actor": "XX",
      "window": 20,
      "outcome": "Q",
      "full": true,
      "n": 1
    },
    {
      "actor": "XY",
      "window": 20,
      "outcome": "F",
      "full": true,
      "n": 1
    },
    {
      "actor": "XY",
      "window": 30,
      "outcome": "F",
      "full": true,
      "n": 1
    },
    {
      "actor": "XX",
      "window": 15,
      "outcome": "F",
      "full": true,
      "n": 2
    },
    {
      "actor": "XY",
      "window": 15,
      "outcome": "Q",
      "full": true,
      "n": 1
    },
    {
      "actor": "XX",
      "window": 55,
      "outcome": "Q",
      "full": true,
      "n": 1
    },
    {
      "actor": "XY",
      "window": 55,
      "outcome": "F",
      "full": true,
      "n": 1
    },
    {
      "actor": "XX",
      "window": 175,
      "outcome": "F",
      "full": true,
      "n": 1
    },
    {
      "actor": "XY",
      "window": 175,
      "outcome": "F",
      "full": true,
      "n": 1
    },
    {
      "actor": "XX",
      "window": 160,
      "outcome": "Q",
      "full": true,
      "n": 1
    },
    {
      "actor": "XY",
      "window": 160,
      "outcome": "F",
      "full": true,
      "n": 1
    },
    {
      "actor": "XY",
      "window": 15,
      "outcome": "F",
      "full": true,
      "n": 1
    },
    {
      "actor": "XX",
      "window": 35,
      "outcome": "F",
      "full": true,
      "n": 2
    },
    {
      "actor": "XY",
      "window": 35,
      "outcome": "Q",
      "full": true,
      "n": 1
    },
    {
      "actor": "XX",
      "window": 20,
      "outcome": "F",
      "full": true,
      "n": 2
    },
    {
      "actor": "XY",
      "window": 20,
      "outcome": "Q",
      "full": true,
      "n": 2
    }
  ],
  "W_complete_opportunity_cases": 4,
  "W_complete_opportunity_drives": 3,
  "any_cell_W": 0,
  "any_cell_I": 3,
  "logical_observations": 233,
  "unique_physical_tasks": 222,
  "validation": [
    {
      "group": "S",
      "classification": "confirmed",
      "n": 21
    },
    {
      "group": "S",
      "classification": "natural_baseline_success",
      "n": 5
    },
    {
      "group": "S",
      "classification": "intervention_failure",
      "n": 3
    },
    {
      "group": "R",
      "classification": "confirmed",
      "n": 4
    },
    {
      "group": "R",
      "classification": "control_success_or_incomplete",
      "n": 1
    }
  ],
  "G_gates": {
    "S": {
      "discovered": 29,
      "sources": 17,
      "confirmed": 21,
      "confirmed_sources": 13,
      "pass_gate": true,
      "coverage_threshold": 6,
      "source_threshold": 4,
      "repeat_fraction": [
        2,
        3
      ],
      "confirmed_source_threshold": 3
    },
    "R": {
      "discovered": 5,
      "sources": 3,
      "confirmed": 4,
      "confirmed_sources": 3,
      "pass_gate": false,
      "coverage_threshold": 6,
      "source_threshold": 4,
      "repeat_fraction": [
        2,
        3
      ],
      "confirmed_source_threshold": 3
    }
  },
  "mechanisms": {
    "timing": {
      "discovered": 13,
      "confirmed": 8,
      "confirmed_sources": 8,
      "passed": false
    },
    "duration": {
      "discovered": 8,
      "confirmed": 6,
      "confirmed_sources": 5,
      "passed": true
    },
    "W": {
      "discovered": 0,
      "confirmed": 0,
      "confirmed_sources": 0,
      "passed": false
    },
    "I": {
      "discovered": 3,
      "confirmed": 2,
      "confirmed_sources": 2,
      "passed": false
    },
    "WI": {
      "discovered": 0,
      "confirmed": 0,
      "confirmed_sources": 0,
      "passed": false
    }
  },
  "W_interpretation": "只约束固定日程的已执行专家组合"
}
```
