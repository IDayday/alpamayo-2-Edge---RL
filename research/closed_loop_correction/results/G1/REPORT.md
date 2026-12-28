# G1 发现阶段

固定 46 个教学场景。当前合格组 S 共 29 场。

{
  "cases": 46,
  "sources": 23,
  "single_coverage_of_M": 0.6304347826086957,
  "single_coverage_of_U": 0.4915254237288136,
  "opportunities": {
    "time_pairs": 53,
    "time_pairs_actually_intervened": 51,
    "time_rescues": 13,
    "duration_pairs": 33,
    "duration_pairs_actually_intervened": 33,
    "duration_rescues": 10
  },
  "groups": {
    "S": 29,
    "no_repeat": 10,
    "R": 5,
    "structure": 1,
    "other": 1
  },
  "student_after_last_at_least_15": {
    "S": 29,
    "R": 5
  },
  "nominal_comparable": 5,
  "observed_mechanisms": {
    "timing": 13,
    "duration": 8,
    "W": 0,
    "I": 3,
    "WI": 0
  },
  "physical_tasks": 224,
  "terminations": {
    "contact_at_fault": 98,
    "off_drivable": 37,
    "goal_reached": 70,
    "contact_not_at_fault": 19
  },
  "new_heads": 0,
  "updates": 0
}

本阶段记录专家辅助后学生接续的结果。训练后自主学习假设尚未测。独立动作流的组门和机制门另行裁决，发现结果不用于放宽门槛。

## 固定动作流复现

{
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
}

{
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
}

## 固定动作流复现

{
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
}

{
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
}
