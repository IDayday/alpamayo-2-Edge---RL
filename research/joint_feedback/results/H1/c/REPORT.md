# H1c：双段纠偏的同钟状态与控制差异

仅使用既有历史；本分析未新增仿真、前向或训练。逐场身份及轨迹保留私有。

主对齐使用名义 executed[g−1] 的实际后状态与分支 ticks[g] 的前状态；未对缺帧插值。控制来自完整五 tick 原生命令与原 N ctx，明确区分同专家、不同专家和不可观测。

```json
{
  "d": {
    "0": {
      "n": 5,
      "observed": 4,
      "missing": {
        "unidentifiable_nominal_same_clock": 1
      },
      "same_expert": 1,
      "different_expert": 3,
      "two_by_two": [
        {
          "state_changed": true,
          "action_changed": true,
          "n": 4
        }
      ],
      "s": {
        "n": 4,
        "mean": 2.521579241414735,
        "median": 1.1383974075592658,
        "min": 0.17811306983828556,
        "max": 7.631409080702123
      },
      "a": {
        "n": 4,
        "mean": 2.556889422626363,
        "median": 2.848336395528823,
        "min": 0.37271515854982473,
        "max": 4.158169740897982
      },
      "same_expert_new": 1,
      "same_expert_new_sources": 1,
      "descriptive_thresholds": {
        "0.05": 1,
        "0.1": 1,
        "0.2": 0
      }
    },
    "1": {
      "n": 5,
      "observed": 3,
      "missing": {
        "unidentifiable_nominal_same_clock": 2
      },
      "same_expert": 1,
      "different_expert": 2,
      "two_by_two": [
        {
          "state_changed": true,
          "action_changed": true,
          "n": 3
        }
      ],
      "s": {
        "n": 3,
        "mean": 1.2907201644855437,
        "median": 0.74316707787905,
        "min": 0.27150977926870057,
        "max": 2.8574836363088805
      },
      "a": {
        "n": 3,
        "mean": 4.179526160818455,
        "median": 4.742603158521954,
        "min": 0.21574270860715394,
        "max": 7.580232615326257
      },
      "same_expert_new": 1,
      "same_expert_new_sources": 1,
      "descriptive_thresholds": {
        "0.05": 1,
        "0.1": 1,
        "0.2": 1
      }
    },
    "2": {
      "n": 5,
      "observed": 2,
      "missing": {
        "unidentifiable_nominal_same_clock": 3
      },
      "same_expert": 0,
      "different_expert": 2,
      "two_by_two": [
        {
          "state_changed": true,
          "action_changed": true,
          "n": 2
        }
      ],
      "s": {
        "n": 2,
        "mean": 2.4052380394852344,
        "median": 2.4052380394852344,
        "min": 1.4537734909684499,
        "max": 3.3567025880020185
      },
      "a": {
        "n": 2,
        "mean": 5.595232249025713,
        "median": 5.595232249025713,
        "min": 4.722175911241114,
        "max": 6.468288586810312
      },
      "same_expert_new": 0,
      "same_expert_new_sources": 0,
      "descriptive_thresholds": {
        "0.05": 0,
        "0.1": 0,
        "0.2": 0
      }
    }
  },
  "v": {
    "0": {
      "n": 5,
      "observed": 4,
      "missing": {
        "unidentifiable_nominal_same_clock": 1
      },
      "same_expert": 1,
      "different_expert": 3,
      "two_by_two": [
        {
          "state_changed": true,
          "action_changed": true,
          "n": 4
        }
      ],
      "s": {
        "n": 4,
        "mean": 2.4621669104091137,
        "median": 1.1670191320738215,
        "min": 0.11143606856539491,
        "max": 7.403193308923417
      },
      "a": {
        "n": 4,
        "mean": 2.5791453796930233,
        "median": 2.932510833434276,
        "min": 0.31325550436823213,
        "max": 4.138304347535309
      },
      "same_expert_new": 1,
      "same_expert_new_sources": 1,
      "descriptive_thresholds": {
        "0.05": 1,
        "0.1": 1,
        "0.2": 0
      }
    },
    "1": {
      "n": 5,
      "observed": 3,
      "missing": {
        "unidentifiable_nominal_same_clock": 2
      },
      "same_expert": 1,
      "different_expert": 2,
      "two_by_two": [
        {
          "state_changed": true,
          "action_changed": true,
          "n": 3
        }
      ],
      "s": {
        "n": 3,
        "mean": 1.3003486396112318,
        "median": 0.7348494432760408,
        "min": 0.18850890914792975,
        "max": 2.977687566409725
      },
      "a": {
        "n": 3,
        "mean": 4.050632796680545,
        "median": 4.7237639210709155,
        "min": 0.15181365660572355,
        "max": 7.276320812364997
      },
      "same_expert_new": 1,
      "same_expert_new_sources": 1,
      "descriptive_thresholds": {
        "0.05": 1,
        "0.1": 1,
        "0.2": 0
      }
    },
    "2": {
      "n": 5,
      "observed": 2,
      "missing": {
        "unidentifiable_nominal_same_clock": 3
      },
      "same_expert": 0,
      "different_expert": 2,
      "two_by_two": [
        {
          "state_changed": true,
          "action_changed": true,
          "n": 2
        }
      ],
      "s": {
        "n": 2,
        "mean": 2.48260971584235,
        "median": 2.48260971584235,
        "min": 1.4318543938889776,
        "max": 3.533365037795722
      },
      "a": {
        "n": 2,
        "mean": 4.663536761964558,
        "median": 4.663536761964558,
        "min": 4.622434969934877,
        "max": 4.70463855399424
      },
      "same_expert_new": 0,
      "same_expert_new_sources": 0,
      "descriptive_thresholds": {
        "0.05": 0,
        "0.1": 0,
        "0.2": 0
      }
    }
  },
  "other_Q_sensitivity": {
    "unique_cases": 10,
    "observed": 7,
    "missing": {
      "unidentifiable_nominal_same_clock": 6
    }
  },
  "conclusion": "仅实例或不可识别，不能替代 H3 准入"
}
```
