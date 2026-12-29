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
      "position_m": {
        "n": 4,
        "mean": 2.480145536871438,
        "median": 1.0826830695995027,
        "min": 0.12380692758462303,
        "max": 7.631409080702123
      },
      "heading_rad": {
        "n": 4,
        "mean": 0.05212613373332209,
        "median": 0.03786697113004611,
        "min": 0.00757796934508459,
        "max": 0.12519262332811154
      },
      "speed_mps": {
        "n": 4,
        "mean": 0.8931631787653662,
        "median": 0.6520736056102425,
        "min": 0.33906298938580104,
        "max": 1.9294425144551786
      },
      "control_mae": {
        "steering": {
          "n": 4,
          "mean": 0.10036520492126781,
          "median": 0.047319963099408086,
          "min": 0.0122694155737283,
          "max": 0.2945514779125268
        },
        "acceleration": {
          "n": 4,
          "mean": 0.35066590275864207,
          "median": 0.3751825906339883,
          "min": 0.05590727378247371,
          "max": 0.596391155984118
        },
        "target_speed": {
          "n": 4,
          "mean": 1.2093623666380329,
          "median": 0.7030312139768096,
          "min": 0.10485124588012695,
          "max": 3.326535792718386
        }
      },
      "mode_counts": {
        "controller": 4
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
      "position_m": {
        "n": 3,
        "mean": 1.2273504197224088,
        "median": 0.5530578435896452,
        "min": 0.27150977926870057,
        "max": 2.8574836363088805
      },
      "heading_rad": {
        "n": 3,
        "mean": 0.05309512264704811,
        "median": 0.0560957853722015,
        "min": 0.00021706706025614864,
        "max": 0.10297251550868669
      },
      "speed_mps": {
        "n": 3,
        "mean": 1.0037358084217498,
        "median": 1.2658064731536898,
        "min": 0.2590667963534594,
        "max": 1.4863341557581
      },
      "control_mae": {
        "steering": {
          "n": 3,
          "mean": 0.22714863905088803,
          "median": 0.02315950863808832,
          "min": 0.01396663621184377,
          "max": 0.644319772302732
        },
        "acceleration": {
          "n": 3,
          "mean": 0.3163786635541636,
          "median": 0.43008709340038787,
          "min": 0.03236140629107309,
          "max": 0.4866874909710299
        },
        "target_speed": {
          "n": 3,
          "mean": 1.4654192939250479,
          "median": 0.5539713382720948,
          "min": 0.04820401668548584,
          "max": 3.794082526817563
        }
      },
      "mode_counts": {
        "controller": 3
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
      "position_m": {
        "n": 2,
        "mean": 2.4052380394852344,
        "median": 2.4052380394852344,
        "min": 1.4537734909684499,
        "max": 3.3567025880020185
      },
      "heading_rad": {
        "n": 2,
        "mean": 0.05045659877841757,
        "median": 0.05045659877841757,
        "min": 0.046277297642751236,
        "max": 0.05463589991408391
      },
      "speed_mps": {
        "n": 2,
        "mean": 1.470775109521417,
        "median": 1.470775109521417,
        "min": 0.5673131594179663,
        "max": 2.3742370596248676
      },
      "control_mae": {
        "steering": {
          "n": 2,
          "mean": 0.30612551232919066,
          "median": 0.30612551232919066,
          "min": 0.06244649477950485,
          "max": 0.5498045298788765
        },
        "acceleration": {
          "n": 2,
          "mean": 0.4018992297889925,
          "median": 0.4018992297889925,
          "min": 0.33935193098232447,
          "max": 0.46444652859566055
        },
        "target_speed": {
          "n": 2,
          "mean": 2.603393280575013,
          "median": 2.603393280575013,
          "min": 1.429045832157135,
          "max": 3.777740728992891
        }
      },
      "mode_counts": {
        "controller": 2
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
      "position_m": {
        "n": 4,
        "mean": 2.434998654426268,
        "median": 1.1126826201081303,
        "min": 0.11143606856539491,
        "max": 7.403193308923417
      },
      "heading_rad": {
        "n": 4,
        "mean": 0.052554937018469916,
        "median": 0.042395939079540756,
        "min": 0.009938641113519164,
        "max": 0.11548922880127899
      },
      "speed_mps": {
        "n": 4,
        "mean": 0.9400445055743099,
        "median": 0.7525893625240303,
        "min": 0.2153468439102184,
        "max": 2.0396524533389604
      },
      "control_mae": {
        "steering": {
          "n": 4,
          "mean": 0.09421987404105334,
          "median": 0.03559616665823123,
          "min": 0.011871913375429477,
          "max": 0.2938152494723214
        },
        "acceleration": {
          "n": 4,
          "mean": 0.3548529877578186,
          "median": 0.3878597393741606,
          "min": 0.04698832565523482,
          "max": 0.5967041466277184
        },
        "target_speed": {
          "n": 4,
          "mean": 1.17048226392321,
          "median": 0.6797046641756193,
          "min": 0.011876249313354492,
          "max": 3.310643478028247
        }
      },
      "mode_counts": {
        "controller": 4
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
      "position_m": {
        "n": 3,
        "mean": 1.2348889267348753,
        "median": 0.5384703046469711,
        "min": 0.18850890914792975,
        "max": 2.977687566409725
      },
      "heading_rad": {
        "n": 3,
        "mean": 0.05020354665401605,
        "median": 0.05518206014148941,
        "min": 0.00041103260911512507,
        "max": 0.09501754721144362
      },
      "speed_mps": {
        "n": 3,
        "mean": 0.9956589012241152,
        "median": 1.379009563582996,
        "min": 0.13826825353726768,
        "max": 1.4696988865520817
      },
      "control_mae": {
        "steering": {
          "n": 3,
          "mean": 0.21771574159410506,
          "median": 0.021755794919803915,
          "min": 0.012904160811486504,
          "max": 0.6184872690510248
        },
        "acceleration": {
          "n": 3,
          "mean": 0.3141636877874429,
          "median": 0.4359355027035979,
          "min": 0.019464404999532576,
          "max": 0.48709115565919836
        },
        "target_speed": {
          "n": 3,
          "mean": 1.4232274395118347,
          "median": 0.47728786468505857,
          "min": 0.013383316993713378,
          "max": 3.7790111368567323
        }
      },
      "mode_counts": {
        "controller": 3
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
      "position_m": {
        "n": 2,
        "mean": 2.48260971584235,
        "median": 2.48260971584235,
        "min": 1.4318543938889776,
        "max": 3.533365037795722
      },
      "heading_rad": {
        "n": 2,
        "mean": 0.05124926944147323,
        "median": 0.05124926944147323,
        "min": 0.04640654491626828,
        "max": 0.05609199396667819
      },
      "speed_mps": {
        "n": 2,
        "mean": 1.5120512513828706,
        "median": 1.5120512513828706,
        "min": 0.6658952304838692,
        "max": 2.358207272281872
      },
      "control_mae": {
        "steering": {
          "n": 2,
          "mean": 0.22740428993214468,
          "median": 0.22740428993214468,
          "min": 0.061901607419824776,
          "max": 0.3929069724444646
        },
        "acceleration": {
          "n": 2,
          "mean": 0.3817358488096977,
          "median": 0.3817358488096977,
          "min": 0.3398680589842513,
          "max": 0.423603638635144
        },
        "target_speed": {
          "n": 2,
          "mean": 2.414264910752512,
          "median": 2.414264910752512,
          "min": 1.0648189783096313,
          "max": 3.763710843195392
        }
      },
      "mode_counts": {
        "controller": 2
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
    },
    "case_aggregates": {
      "cases": 10,
      "observed_cases": 6,
      "same_expert_new_cases": 2,
      "case_mean_s": {
        "n": 6,
        "mean": 1.8150552297193383,
        "median": 0.41460370805358404,
        "min": 0.15292006638820776,
        "max": 7.631409080702123
      }
    }
  },
  "conclusion": "仅实例或不可识别，不能替代 H3 准入"
}
```
