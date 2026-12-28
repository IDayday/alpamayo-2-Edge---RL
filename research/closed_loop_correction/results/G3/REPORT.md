# 最终研究判定

介入时机、多专家与间隔机制分别按固定动作流的复现门判定，训练后自主增益按同批全量配对判据判定。

{
  "state": "FINAL",
  "route": "single",
  "findings": {
    "H3a": null,
    "H3b": null,
    "H3c": {
      "use": false,
      "veto": true,
      "unresolved_risk": false,
      "local": false
    },
    "decision": "retain_N_risk_or_reverse",
    "next_direction": "定位预注册组别中的责任接触、严格成功和监督冲突。"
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
  "budget": {
    "arms": [
      "C",
      "N"
    ],
    "new_heads": 2,
    "updates": 6000,
    "episodes": 1120
  },
  "hypothesis_states": {
    "H3a": "未测",
    "H3b": "未测",
    "H3c": "未决"
  },
  "primary_comparison": "C-N",
  "primary_evidence": {
    "full": {
      "contrast": {
        "C": 1.0,
        "N": -1.0
      },
      "cases": 280,
      "drives": 43,
      "orders": {
        "1222251": {
          "ds": -0.051757142857142925,
          "success": 1.0,
          "strict": 1.0,
          "fault": 0.0
        },
        "1222252": {
          "ds": -0.7876821428571428,
          "success": -4.0,
          "strict": -5.0,
          "fault": 5.0
        }
      },
      "mean": {
        "ds": -0.4197196428571431,
        "success": -1.5,
        "strict": -2.0,
        "fault": 2.5
      },
      "interval": [
        -2.430740240337351,
        1.6176968763358495
      ],
      "delete_one": [
        -0.9423936567164178,
        -0.016011583011582925
      ],
      "stable": false,
      "local": false,
      "contribution_to_full_ds": -0.4197196428571431
    },
    "T": {
      "contrast": {
        "C": 1.0,
        "N": -1.0
      },
      "cases": 29,
      "drives": 17,
      "orders": {
        "1222251": {
          "ds": -1.1122413793103456,
          "success": 2.0,
          "strict": 2.0,
          "fault": -2.0
        },
        "1222252": {
          "ds": -1.4355862068965513,
          "success": -1.0,
          "strict": -1.0,
          "fault": -2.0
        }
      },
      "mean": {
        "ds": -1.2739137931034488,
        "success": 0.5,
        "strict": 0.5,
        "fault": -2.0
      },
      "interval": [
        -14.64209703249337,
        12.628907338709666
      ],
      "delete_one": [
        -6.61475,
        1.698910714285715
      ],
      "stable": false,
      "local": false,
      "contribution_to_full_ds": -0.13194107142857148
    },
    "U": {
      "contrast": {
        "C": 1.0,
        "N": -1.0
      },
      "cases": 59,
      "drives": 26,
      "orders": {
        "1222251": {
          "ds": 1.0573898305084748,
          "success": 3.0,
          "strict": 2.0,
          "fault": -3.0
        },
        "1222252": {
          "ds": 0.06391525423728803,
          "success": -1.0,
          "strict": -2.0,
          "fault": -1.0
        }
      },
      "mean": {
        "ds": 0.5606525423728805,
        "success": 1.0,
        "strict": 0.0,
        "fault": -2.0
      },
      "interval": [
        -6.60080888339921,
        8.322262970588232
      ],
      "delete_one": [
        -1.820741071428571,
        2.0274396551724143
      ],
      "stable": false,
      "local": false,
      "contribution_to_full_ds": 0.11813749999999981
    },
    "K": {
      "contrast": {
        "C": 1.0,
        "N": -1.0
      },
      "cases": 221,
      "drives": 42,
      "orders": {
        "1222251": {
          "ds": -0.34786425339366533,
          "success": -2.0,
          "strict": -1.0,
          "fault": 3.0
        },
        "1222252": {
          "ds": -1.0150316742081447,
          "success": -3.0,
          "strict": -3.0,
          "fault": 6.0
        }
      },
      "mean": {
        "ds": -0.6814479638009051,
        "success": -2.5,
        "strict": -2.0,
        "fault": 4.5
      },
      "interval": [
        -2.421082387344613,
        1.1345674403202755
      ],
      "delete_one": [
        -1.3146105769230767,
        -0.2736032863849764
      ],
      "stable": false,
      "local": false,
      "contribution_to_full_ds": -0.5378571428571429
    },
    "target_only_scale": {
      "target_cases": 29,
      "full_panel_cases": 280,
      "target_ds_needed_for_full_plus_one_if_all_other_cases_unchanged": 9.655172413793103
    }
  },
  "replacement_of_N": false,
  "deployment_authorized": false
}

全部比较、修复与旧成功丢失、严格成功、责任接触、目标组和其他组的贡献见 effects.json。完整逐回合证据留在服务器。两个训练顺序及同库动作流均不能代表独立道路。

唯一后续方向为定位预注册组别中的责任接触、严格成功和监督冲突。本轮不自动执行新的课题。
