# H1a：历史行为变化、风险与曝光

仅使用既有历史；本分析未新增仿真、前向或训练。逐场身份及轨迹保留私有。

配对区间按 drive 整组重采样 20,000 次，种子 241223。终止类别保留原生未知项。低速代理不证明等待不合理；效率缺测不以零补齐。

```json
{
  "valid_pairs": 560,
  "groups": {
    "S": {
      "cases": 29,
      "sources": 17,
      "effect": {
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
        "contribution_to_full_ds": -0.13194107142857148
      },
      "orders": {
        "1222251": {
          "N": {
            "n": 29,
            "ds_mean": 63.32106896551724,
            "success": 12,
            "strict": 12,
            "fault": 11,
            "contact": 12
          },
          "C": {
            "n": 29,
            "ds_mean": 62.208827586206894,
            "success": 14,
            "strict": 14,
            "fault": 9,
            "contact": 11
          },
          "flips": {
            "success": {
              "00": 12,
              "01": 5,
              "10": 3,
              "11": 9
            },
            "strict": {
              "00": 12,
              "01": 5,
              "10": 3,
              "11": 9
            },
            "fault": {
              "00": 17,
              "01": 1,
              "10": 3,
              "11": 8
            }
          },
          "termination_matrix": [
            {
              "N": "contact_at_fault",
              "C": "contact_at_fault",
              "n": 8
            },
            {
              "N": "contact_at_fault",
              "C": "goal_reached",
              "n": 3
            },
            {
              "N": "contact_not_at_fault",
              "C": "contact_not_at_fault",
              "n": 1
            },
            {
              "N": "goal_reached",
              "C": "contact_at_fault",
              "n": 1
            },
            {
              "N": "goal_reached",
              "C": "goal_reached",
              "n": 9
            },
            {
              "N": "goal_reached",
              "C": "off_drivable",
              "n": 3
            },
            {
              "N": "off_drivable",
              "C": "contact_not_at_fault",
              "n": 1
            },
            {
              "N": "off_drivable",
              "C": "goal_reached",
              "n": 2
            },
            {
              "N": "off_drivable",
              "C": "off_drivable",
              "n": 1
            }
          ],
          "coarse_matrix": [
            {
              "N": "fault_contact",
              "C": "fault_contact",
              "n": 8
            },
            {
              "N": "fault_contact",
              "C": "strict_success",
              "n": 3
            },
            {
              "N": "noncontact_offroad",
              "C": "noncontact_offroad",
              "n": 1
            },
            {
              "N": "noncontact_offroad",
              "C": "other_contact",
              "n": 1
            },
            {
              "N": "noncontact_offroad",
              "C": "strict_success",
              "n": 2
            },
            {
              "N": "other:goal_reached",
              "C": "noncontact_offroad",
              "n": 1
            },
            {
              "N": "other_contact",
              "C": "other_contact",
              "n": 1
            },
            {
              "N": "strict_success",
              "C": "fault_contact",
              "n": 1
            },
            {
              "N": "strict_success",
              "C": "noncontact_offroad",
              "n": 2
            },
            {
              "N": "strict_success",
              "C": "strict_success",
              "n": 9
            }
          ],
          "fault_removed_destinations": {
            "strict_success": 3
          },
          "fault_added_origins": {
            "strict_success": 1
          },
          "K_strict_deterioration": {},
          "endpoint_progress_N": {
            "n": 29,
            "mean": 70.94896551724138,
            "median": 88.81,
            "min": 9.52,
            "max": 100.0
          },
          "endpoint_progress_C": {
            "n": 29,
            "mean": 67.92241379310344,
            "median": 87.27,
            "min": 9.52,
            "max": 100.0
          },
          "comfort_N": {
            "n": 29,
            "mean": 0.9628655172413794,
            "median": 1.0,
            "min": 0.0,
            "max": 1.0
          },
          "comfort_C": {
            "n": 29,
            "mean": 0.9545965517241379,
            "median": 1.0,
            "min": 0.0,
            "max": 1.0
          },
          "end_N": {
            "n": 29,
            "mean": 192.6551724137931,
            "median": 211.0,
            "min": 41.0,
            "max": 358.0
          },
          "end_C": {
            "n": 29,
            "mean": 180.93103448275863,
            "median": 211.0,
            "min": 31.0,
            "max": 371.0
          },
          "common_valid_interval_speed_delta": {
            "n": 29,
            "mean": -0.03984802404830263,
            "median": -0.01934192746772146,
            "min": -0.7668400649078577,
            "max": 0.47320450814724385
          },
          "common_valid_interval_speed_N": {
            "n": 29,
            "mean": 5.16526906288232,
            "median": 4.686586941906583,
            "min": 2.0573172326078235,
            "max": 9.60209741567572
          },
          "common_valid_interval_speed_C": {
            "n": 29,
            "mean": 5.125421038834018,
            "median": 4.717539192360343,
            "min": 2.159280702139696,
            "max": 9.837974693626165
          },
          "non_goal_low_speed_30_ticks": {
            "N": 0,
            "C": 0
          },
          "efficiency_N": {
            "n": 12,
            "mean": 196.4725,
            "median": 192.63,
            "min": 101.15,
            "max": 317.5
          },
          "efficiency_C": {
            "n": 13,
            "mean": 201.90923076923076,
            "median": 196.01,
            "min": 97.9,
            "max": 316.42
          }
        },
        "1222252": {
          "N": {
            "n": 29,
            "ds_mean": 67.44196551724139,
            "success": 15,
            "strict": 15,
            "fault": 10,
            "contact": 12
          },
          "C": {
            "n": 29,
            "ds_mean": 66.00637931034483,
            "success": 14,
            "strict": 14,
            "fault": 8,
            "contact": 10
          },
          "flips": {
            "success": {
              "00": 9,
              "01": 5,
              "10": 6,
              "11": 9
            },
            "strict": {
              "00": 9,
              "01": 5,
              "10": 6,
              "11": 9
            },
            "fault": {
              "00": 16,
              "01": 3,
              "10": 5,
              "11": 5
            }
          },
          "termination_matrix": [
            {
              "N": "contact_at_fault",
              "C": "contact_at_fault",
              "n": 5
            },
            {
              "N": "contact_at_fault",
              "C": "goal_reached",
              "n": 5
            },
            {
              "N": "contact_not_at_fault",
              "C": "contact_at_fault",
              "n": 1
            },
            {
              "N": "contact_not_at_fault",
              "C": "contact_not_at_fault",
              "n": 1
            },
            {
              "N": "goal_reached",
              "C": "contact_at_fault",
              "n": 2
            },
            {
              "N": "goal_reached",
              "C": "contact_not_at_fault",
              "n": 1
            },
            {
              "N": "goal_reached",
              "C": "goal_reached",
              "n": 9
            },
            {
              "N": "goal_reached",
              "C": "off_drivable",
              "n": 3
            },
            {
              "N": "off_drivable",
              "C": "off_drivable",
              "n": 2
            }
          ],
          "coarse_matrix": [
            {
              "N": "fault_contact",
              "C": "fault_contact",
              "n": 5
            },
            {
              "N": "fault_contact",
              "C": "strict_success",
              "n": 5
            },
            {
              "N": "noncontact_offroad",
              "C": "noncontact_offroad",
              "n": 2
            },
            {
              "N": "other_contact",
              "C": "fault_contact",
              "n": 1
            },
            {
              "N": "other_contact",
              "C": "other_contact",
              "n": 1
            },
            {
              "N": "strict_success",
              "C": "fault_contact",
              "n": 2
            },
            {
              "N": "strict_success",
              "C": "noncontact_offroad",
              "n": 3
            },
            {
              "N": "strict_success",
              "C": "other_contact",
              "n": 1
            },
            {
              "N": "strict_success",
              "C": "strict_success",
              "n": 9
            }
          ],
          "fault_removed_destinations": {
            "strict_success": 5
          },
          "fault_added_origins": {
            "strict_success": 2,
            "other_contact": 1
          },
          "K_strict_deterioration": {},
          "endpoint_progress_N": {
            "n": 29,
            "mean": 73.23034482758621,
            "median": 100.0,
            "min": 9.52,
            "max": 100.0
          },
          "endpoint_progress_C": {
            "n": 29,
            "mean": 71.57862068965517,
            "median": 86.69,
            "min": 9.52,
            "max": 100.0
          },
          "comfort_N": {
            "n": 29,
            "mean": 0.9628655172413794,
            "median": 1.0,
            "min": 0.0,
            "max": 1.0
          },
          "comfort_C": {
            "n": 29,
            "mean": 0.9503620689655172,
            "median": 1.0,
            "min": 0.0,
            "max": 1.0
          },
          "end_N": {
            "n": 29,
            "mean": 195.3793103448276,
            "median": 204.0,
            "min": 42.0,
            "max": 370.0
          },
          "end_C": {
            "n": 29,
            "mean": 197.0,
            "median": 218.0,
            "min": 32.0,
            "max": 383.0
          },
          "common_valid_interval_speed_delta": {
            "n": 29,
            "mean": -0.08434662145901725,
            "median": -0.032792431661687695,
            "min": -0.789767406139199,
            "max": 0.4283444156896797
          },
          "common_valid_interval_speed_N": {
            "n": 29,
            "mean": 5.163359220966642,
            "median": 4.6937844432390365,
            "min": 2.092992760942496,
            "max": 9.498299648985267
          },
          "common_valid_interval_speed_C": {
            "n": 29,
            "mean": 5.0790125995076245,
            "median": 4.673186967393704,
            "min": 2.152733299381872,
            "max": 9.8042135797441
          },
          "non_goal_low_speed_30_ticks": {
            "N": 0,
            "C": 0
          },
          "efficiency_N": {
            "n": 12,
            "mean": 199.965,
            "median": 192.025,
            "min": 100.67,
            "max": 318.55
          },
          "efficiency_C": {
            "n": 13,
            "mean": 202.15769230769232,
            "median": 195.37,
            "min": 97.94,
            "max": 361.96
          }
        }
      },
      "order_direction": {
        "positive_both": 4,
        "negative_both": 7,
        "opposite": 6
      }
    },
    "M_without_S": {
      "cases": 17,
      "sources": 11,
      "effect": {
        "contrast": {
          "C": 1.0,
          "N": -1.0
        },
        "cases": 17,
        "drives": 11,
        "orders": {
          "1222251": {
            "ds": 1.1160588235294118,
            "success": 0.0,
            "strict": 0.0,
            "fault": 0.0
          },
          "1222252": {
            "ds": -1.945764705882354,
            "success": 0.0,
            "strict": 0.0,
            "fault": 2.0
          }
        },
        "mean": {
          "ds": -0.414852941176471,
          "success": 0.0,
          "strict": 0.0,
          "fault": 1.0
        },
        "interval": [
          -1.3094543660287086,
          0.3318541176470586
        ],
        "delete_one": [
          -0.6480357142857146,
          -0.10725000000000046
        ],
        "contribution_to_full_ds": -0.025187500000000022
      },
      "orders": {
        "1222251": {
          "N": {
            "n": 17,
            "ds_mean": 37.626411764705885,
            "success": 2,
            "strict": 1,
            "fault": 10,
            "contact": 12
          },
          "C": {
            "n": 17,
            "ds_mean": 38.74247058823529,
            "success": 2,
            "strict": 1,
            "fault": 10,
            "contact": 12
          },
          "flips": {
            "success": {
              "00": 15,
              "01": 0,
              "10": 0,
              "11": 2
            },
            "strict": {
              "00": 16,
              "01": 0,
              "10": 0,
              "11": 1
            },
            "fault": {
              "00": 6,
              "01": 1,
              "10": 1,
              "11": 9
            }
          },
          "termination_matrix": [
            {
              "N": "contact_at_fault",
              "C": "contact_at_fault",
              "n": 9
            },
            {
              "N": "contact_at_fault",
              "C": "off_drivable",
              "n": 1
            },
            {
              "N": "contact_not_at_fault",
              "C": "contact_not_at_fault",
              "n": 2
            },
            {
              "N": "goal_reached",
              "C": "goal_reached",
              "n": 1
            },
            {
              "N": "off_drivable",
              "C": "contact_at_fault",
              "n": 1
            },
            {
              "N": "off_drivable",
              "C": "off_drivable",
              "n": 3
            }
          ],
          "coarse_matrix": [
            {
              "N": "fault_contact",
              "C": "fault_contact",
              "n": 9
            },
            {
              "N": "fault_contact",
              "C": "noncontact_offroad",
              "n": 1
            },
            {
              "N": "noncontact_nonstrict_success",
              "C": "noncontact_nonstrict_success",
              "n": 1
            },
            {
              "N": "noncontact_offroad",
              "C": "fault_contact",
              "n": 1
            },
            {
              "N": "noncontact_offroad",
              "C": "noncontact_offroad",
              "n": 2
            },
            {
              "N": "other_contact",
              "C": "other_contact",
              "n": 2
            },
            {
              "N": "strict_success",
              "C": "strict_success",
              "n": 1
            }
          ],
          "fault_removed_destinations": {
            "noncontact_offroad": 1
          },
          "fault_added_origins": {
            "noncontact_offroad": 1
          },
          "K_strict_deterioration": {},
          "endpoint_progress_N": {
            "n": 17,
            "mean": 45.353529411764704,
            "median": 40.01,
            "min": 4.38,
            "max": 100.0
          },
          "endpoint_progress_C": {
            "n": 17,
            "mean": 45.94470588235294,
            "median": 40.01,
            "min": 4.38,
            "max": 100.0
          },
          "comfort_N": {
            "n": 17,
            "mean": 0.9327705882352941,
            "median": 1.0,
            "min": 0.0,
            "max": 1.0
          },
          "comfort_C": {
            "n": 17,
            "mean": 0.8970588235294118,
            "median": 1.0,
            "min": 0.0,
            "max": 1.0
          },
          "end_N": {
            "n": 17,
            "mean": 155.11764705882354,
            "median": 122.0,
            "min": 20.0,
            "max": 509.0
          },
          "end_C": {
            "n": 17,
            "mean": 157.64705882352942,
            "median": 138.0,
            "min": 20.0,
            "max": 432.0
          },
          "common_valid_interval_speed_delta": {
            "n": 17,
            "mean": -0.06487868261139404,
            "median": -0.06155859238933765,
            "min": -0.2848345632106692,
            "max": 0.060799320577725725
          },
          "common_valid_interval_speed_N": {
            "n": 17,
            "mean": 3.565971917743648,
            "median": 3.514989461900119,
            "min": 0.9339843388756613,
            "max": 7.402325116637545
          },
          "common_valid_interval_speed_C": {
            "n": 17,
            "mean": 3.501093235132254,
            "median": 3.4406948181303094,
            "min": 0.9647972488517662,
            "max": 7.453243033304402
          },
          "non_goal_low_speed_30_ticks": {
            "N": 1,
            "C": 1
          },
          "efficiency_N": {
            "n": 7,
            "mean": 154.81142857142856,
            "median": 137.83,
            "min": 59.26,
            "max": 334.65
          },
          "efficiency_C": {
            "n": 7,
            "mean": 154.6757142857143,
            "median": 135.93,
            "min": 59.06,
            "max": 334.05
          }
        },
        "1222252": {
          "N": {
            "n": 17,
            "ds_mean": 39.13617647058824,
            "success": 2,
            "strict": 1,
            "fault": 9,
            "contact": 11
          },
          "C": {
            "n": 17,
            "ds_mean": 37.190411764705885,
            "success": 2,
            "strict": 1,
            "fault": 11,
            "contact": 13
          },
          "flips": {
            "success": {
              "00": 15,
              "01": 0,
              "10": 0,
              "11": 2
            },
            "strict": {
              "00": 16,
              "01": 0,
              "10": 0,
              "11": 1
            },
            "fault": {
              "00": 6,
              "01": 2,
              "10": 0,
              "11": 9
            }
          },
          "termination_matrix": [
            {
              "N": "contact_at_fault",
              "C": "contact_at_fault",
              "n": 9
            },
            {
              "N": "contact_not_at_fault",
              "C": "contact_not_at_fault",
              "n": 2
            },
            {
              "N": "goal_reached",
              "C": "goal_reached",
              "n": 1
            },
            {
              "N": "off_drivable",
              "C": "contact_at_fault",
              "n": 2
            },
            {
              "N": "off_drivable",
              "C": "off_drivable",
              "n": 3
            }
          ],
          "coarse_matrix": [
            {
              "N": "fault_contact",
              "C": "fault_contact",
              "n": 9
            },
            {
              "N": "noncontact_nonstrict_success",
              "C": "noncontact_nonstrict_success",
              "n": 1
            },
            {
              "N": "noncontact_offroad",
              "C": "fault_contact",
              "n": 2
            },
            {
              "N": "noncontact_offroad",
              "C": "noncontact_offroad",
              "n": 2
            },
            {
              "N": "other_contact",
              "C": "other_contact",
              "n": 2
            },
            {
              "N": "strict_success",
              "C": "strict_success",
              "n": 1
            }
          ],
          "fault_removed_destinations": {},
          "fault_added_origins": {
            "noncontact_offroad": 2
          },
          "K_strict_deterioration": {},
          "endpoint_progress_N": {
            "n": 17,
            "mean": 45.481764705882355,
            "median": 40.01,
            "min": 4.38,
            "max": 100.0
          },
          "endpoint_progress_C": {
            "n": 17,
            "mean": 45.95058823529412,
            "median": 40.01,
            "min": 4.38,
            "max": 100.0
          },
          "comfort_N": {
            "n": 17,
            "mean": 0.9327705882352941,
            "median": 1.0,
            "min": 0.0,
            "max": 1.0
          },
          "comfort_C": {
            "n": 17,
            "mean": 0.9327705882352941,
            "median": 1.0,
            "min": 0.0,
            "max": 1.0
          },
          "end_N": {
            "n": 17,
            "mean": 154.23529411764707,
            "median": 118.0,
            "min": 20.0,
            "max": 500.0
          },
          "end_C": {
            "n": 17,
            "mean": 156.35294117647058,
            "median": 137.0,
            "min": 20.0,
            "max": 454.0
          },
          "common_valid_interval_speed_delta": {
            "n": 17,
            "mean": -0.04634432334874449,
            "median": -0.04286139013711358,
            "min": -0.1897195163322263,
            "max": 0.09326888794409269
          },
          "common_valid_interval_speed_N": {
            "n": 17,
            "mean": 3.570583552926764,
            "median": 3.4006743230107537,
            "min": 0.9606195622008123,
            "max": 7.308738243032427
          },
          "common_valid_interval_speed_C": {
            "n": 17,
            "mean": 3.5242392295780194,
            "median": 3.3993780209319415,
            "min": 0.9937418607434358,
            "max": 7.3717409147587105
          },
          "non_goal_low_speed_30_ticks": {
            "N": 1,
            "C": 1
          },
          "efficiency_N": {
            "n": 7,
            "mean": 159.50142857142856,
            "median": 145.76,
            "min": 59.25,
            "max": 335.26
          },
          "efficiency_C": {
            "n": 7,
            "mean": 158.0742857142857,
            "median": 146.12,
            "min": 59.05,
            "max": 330.41
          }
        }
      },
      "order_direction": {
        "positive_both": 3,
        "negative_both": 2,
        "opposite": 3
      }
    },
    "U_without_M": {
      "cases": 13,
      "sources": 9,
      "effect": {
        "contrast": {
          "C": 1.0,
          "N": -1.0
        },
        "cases": 13,
        "drives": 9,
        "orders": {
          "1222251": {
            "ds": 5.820615384615385,
            "success": 1.0,
            "strict": 0.0,
            "fault": -1.0
          },
          "1222252": {
            "ds": 6.037,
            "success": 0.0,
            "strict": -1.0,
            "fault": -1.0
          }
        },
        "mean": {
          "ds": 5.928807692307694,
          "success": 0.5,
          "strict": -0.5,
          "fault": -1.0
        },
        "interval": [
          0.08103750000000001,
          17.02280288461538
        ],
        "delete_one": [
          0.3817272727272725,
          6.997318181818182
        ],
        "contribution_to_full_ds": 0.27526607142857146
      },
      "orders": {
        "1222251": {
          "N": {
            "n": 13,
            "ds_mean": 21.761153846153846,
            "success": 1,
            "strict": 1,
            "fault": 8,
            "contact": 8
          },
          "C": {
            "n": 13,
            "ds_mean": 27.581769230769233,
            "success": 2,
            "strict": 1,
            "fault": 7,
            "contact": 7
          },
          "flips": {
            "success": {
              "00": 11,
              "01": 1,
              "10": 0,
              "11": 1
            },
            "strict": {
              "00": 12,
              "01": 0,
              "10": 0,
              "11": 1
            },
            "fault": {
              "00": 5,
              "01": 0,
              "10": 1,
              "11": 7
            }
          },
          "termination_matrix": [
            {
              "N": "contact_at_fault",
              "C": "contact_at_fault",
              "n": 7
            },
            {
              "N": "contact_at_fault",
              "C": "off_drivable",
              "n": 1
            },
            {
              "N": "goal_reached",
              "C": "goal_reached",
              "n": 1
            },
            {
              "N": "off_drivable",
              "C": "off_drivable",
              "n": 4
            }
          ],
          "coarse_matrix": [
            {
              "N": "fault_contact",
              "C": "fault_contact",
              "n": 7
            },
            {
              "N": "fault_contact",
              "C": "noncontact_nonstrict_success",
              "n": 1
            },
            {
              "N": "noncontact_offroad",
              "C": "noncontact_offroad",
              "n": 4
            },
            {
              "N": "strict_success",
              "C": "strict_success",
              "n": 1
            }
          ],
          "fault_removed_destinations": {
            "noncontact_nonstrict_success": 1
          },
          "fault_added_origins": {},
          "K_strict_deterioration": {},
          "endpoint_progress_N": {
            "n": 13,
            "mean": 27.51153846153846,
            "median": 11.65,
            "min": 0.0,
            "max": 100.0
          },
          "endpoint_progress_C": {
            "n": 13,
            "mean": 31.993076923076924,
            "median": 12.08,
            "min": 0.0,
            "max": 100.0
          },
          "comfort_N": {
            "n": 12,
            "mean": 0.8583333333333334,
            "median": 1.0,
            "min": 0.0,
            "max": 1.0
          },
          "comfort_C": {
            "n": 12,
            "mean": 0.8537,
            "median": 1.0,
            "min": 0.0,
            "max": 1.0
          },
          "end_N": {
            "n": 13,
            "mean": 206.53846153846155,
            "median": 137.0,
            "min": 34.0,
            "max": 394.0
          },
          "end_C": {
            "n": 13,
            "mean": 208.6153846153846,
            "median": 134.0,
            "min": 33.0,
            "max": 394.0
          },
          "common_valid_interval_speed_delta": {
            "n": 13,
            "mean": -0.03851439019590205,
            "median": 0.0036839079193521926,
            "min": -0.5243658878542569,
            "max": 0.24378598748706334
          },
          "common_valid_interval_speed_N": {
            "n": 13,
            "mean": 4.070074438167067,
            "median": 3.7564602590807503,
            "min": 0.8556032995594881,
            "max": 7.865908438563347
          },
          "common_valid_interval_speed_C": {
            "n": 13,
            "mean": 4.0315600479711655,
            "median": 3.5695745827722223,
            "min": 0.7127631973305073,
            "max": 8.006896143555641
          },
          "non_goal_low_speed_30_ticks": {
            "N": 0,
            "C": 0
          },
          "efficiency_N": {
            "n": 8,
            "mean": 176.9125,
            "median": 131.325,
            "min": 49.41,
            "max": 360.29
          },
          "efficiency_C": {
            "n": 8,
            "mean": 177.63375,
            "median": 132.715,
            "min": 39.11,
            "max": 361.67
          }
        },
        "1222252": {
          "N": {
            "n": 13,
            "ds_mean": 21.81876923076923,
            "success": 1,
            "strict": 1,
            "fault": 8,
            "contact": 8
          },
          "C": {
            "n": 13,
            "ds_mean": 27.85576923076923,
            "success": 1,
            "strict": 0,
            "fault": 7,
            "contact": 7
          },
          "flips": {
            "success": {
              "00": 11,
              "01": 1,
              "10": 1,
              "11": 0
            },
            "strict": {
              "00": 12,
              "01": 0,
              "10": 1,
              "11": 0
            },
            "fault": {
              "00": 5,
              "01": 0,
              "10": 1,
              "11": 7
            }
          },
          "termination_matrix": [
            {
              "N": "contact_at_fault",
              "C": "contact_at_fault",
              "n": 7
            },
            {
              "N": "contact_at_fault",
              "C": "off_drivable",
              "n": 1
            },
            {
              "N": "goal_reached",
              "C": "goal_reached",
              "n": 1
            },
            {
              "N": "off_drivable",
              "C": "off_drivable",
              "n": 4
            }
          ],
          "coarse_matrix": [
            {
              "N": "fault_contact",
              "C": "fault_contact",
              "n": 7
            },
            {
              "N": "fault_contact",
              "C": "noncontact_nonstrict_success",
              "n": 1
            },
            {
              "N": "noncontact_offroad",
              "C": "noncontact_offroad",
              "n": 4
            },
            {
              "N": "strict_success",
              "C": "other:goal_reached",
              "n": 1
            }
          ],
          "fault_removed_destinations": {
            "noncontact_nonstrict_success": 1
          },
          "fault_added_origins": {},
          "K_strict_deterioration": {},
          "endpoint_progress_N": {
            "n": 13,
            "mean": 27.616923076923076,
            "median": 11.67,
            "min": 0.0,
            "max": 100.0
          },
          "endpoint_progress_C": {
            "n": 13,
            "mean": 32.262307692307694,
            "median": 12.25,
            "min": 0.0,
            "max": 100.0
          },
          "comfort_N": {
            "n": 12,
            "mean": 0.8583333333333334,
            "median": 1.0,
            "min": 0.0,
            "max": 1.0
          },
          "comfort_C": {
            "n": 12,
            "mean": 0.8263916666666666,
            "median": 1.0,
            "min": 0.0,
            "max": 1.0
          },
          "end_N": {
            "n": 13,
            "mean": 201.69230769230768,
            "median": 137.0,
            "min": 34.0,
            "max": 377.0
          },
          "end_C": {
            "n": 13,
            "mean": 199.6153846153846,
            "median": 135.0,
            "min": 33.0,
            "max": 391.0
          },
          "common_valid_interval_speed_delta": {
            "n": 13,
            "mean": 0.026618485609945026,
            "median": 0.037079034490396595,
            "min": -0.3825086324536739,
            "max": 0.34350473891012356
          },
          "common_valid_interval_speed_N": {
            "n": 13,
            "mean": 3.9953780964203225,
            "median": 3.2995476469702916,
            "min": 0.8601233033436495,
            "max": 7.794336169958115
          },
          "common_valid_interval_speed_C": {
            "n": 13,
            "mean": 4.021996582030267,
            "median": 3.466372519092099,
            "min": 0.7353941375649392,
            "max": 7.9789895588159565
          },
          "non_goal_low_speed_30_ticks": {
            "N": 0,
            "C": 0
          },
          "efficiency_N": {
            "n": 8,
            "mean": 176.26125,
            "median": 132.49,
            "min": 51.07,
            "max": 358.64
          },
          "efficiency_C": {
            "n": 8,
            "mean": 178.8175,
            "median": 134.9,
            "min": 40.16,
            "max": 361.39
          }
        }
      },
      "order_direction": {
        "positive_both": 4,
        "negative_both": 1,
        "opposite": 0
      }
    },
    "K": {
      "cases": 221,
      "sources": 42,
      "effect": {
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
        "contribution_to_full_ds": -0.5378571428571429
      },
      "orders": {
        "1222251": {
          "N": {
            "n": 221,
            "ds_mean": 97.06154298642534,
            "success": 212,
            "strict": 210,
            "fault": 3,
            "contact": 3
          },
          "C": {
            "n": 221,
            "ds_mean": 96.71367873303167,
            "success": 210,
            "strict": 209,
            "fault": 6,
            "contact": 6
          },
          "flips": {
            "success": {
              "00": 3,
              "01": 6,
              "10": 8,
              "11": 204
            },
            "strict": {
              "00": 5,
              "01": 6,
              "10": 7,
              "11": 203
            },
            "fault": {
              "00": 212,
              "01": 6,
              "10": 3,
              "11": 0
            }
          },
          "termination_matrix": [
            {
              "N": "contact_at_fault",
              "C": "goal_reached",
              "n": 3
            },
            {
              "N": "goal_reached",
              "C": "contact_at_fault",
              "n": 5
            },
            {
              "N": "goal_reached",
              "C": "goal_reached",
              "n": 203
            },
            {
              "N": "goal_reached",
              "C": "off_drivable",
              "n": 2
            },
            {
              "N": "off_drivable",
              "C": "contact_at_fault",
              "n": 1
            },
            {
              "N": "off_drivable",
              "C": "goal_reached",
              "n": 3
            },
            {
              "N": "off_drivable",
              "C": "off_drivable",
              "n": 4
            }
          ],
          "coarse_matrix": [
            {
              "N": "fault_contact",
              "C": "strict_success",
              "n": 3
            },
            {
              "N": "noncontact_nonstrict_success",
              "C": "fault_contact",
              "n": 1
            },
            {
              "N": "noncontact_nonstrict_success",
              "C": "noncontact_nonstrict_success",
              "n": 1
            },
            {
              "N": "noncontact_offroad",
              "C": "noncontact_offroad",
              "n": 3
            },
            {
              "N": "noncontact_offroad",
              "C": "strict_success",
              "n": 3
            },
            {
              "N": "strict_success",
              "C": "fault_contact",
              "n": 5
            },
            {
              "N": "strict_success",
              "C": "noncontact_offroad",
              "n": 2
            },
            {
              "N": "strict_success",
              "C": "strict_success",
              "n": 203
            }
          ],
          "fault_removed_destinations": {
            "strict_success": 3
          },
          "fault_added_origins": {
            "strict_success": 5,
            "noncontact_nonstrict_success": 1
          },
          "K_strict_deterioration": {
            "fault_contact": 5,
            "noncontact_offroad": 2
          },
          "endpoint_progress_N": {
            "n": 221,
            "mean": 97.34162895927602,
            "median": 100.0,
            "min": 12.36,
            "max": 100.0
          },
          "endpoint_progress_C": {
            "n": 221,
            "mean": 97.2464705882353,
            "median": 100.0,
            "min": 11.08,
            "max": 100.0
          },
          "comfort_N": {
            "n": 221,
            "mean": 0.9932769230769231,
            "median": 1.0,
            "min": 0.875,
            "max": 1.0
          },
          "comfort_C": {
            "n": 221,
            "mean": 0.9891235294117647,
            "median": 1.0,
            "min": 0.5,
            "max": 1.0
          },
          "end_N": {
            "n": 221,
            "mean": 252.5339366515837,
            "median": 246.0,
            "min": 46.0,
            "max": 664.0
          },
          "end_C": {
            "n": 221,
            "mean": 252.82805429864254,
            "median": 245.0,
            "min": 53.0,
            "max": 569.0
          },
          "common_valid_interval_speed_delta": {
            "n": 221,
            "mean": -0.04545368013264924,
            "median": -0.007773523729337157,
            "min": -3.1101944962538233,
            "max": 0.33553002353392125
          },
          "common_valid_interval_speed_N": {
            "n": 221,
            "mean": 4.717718422779837,
            "median": 4.406368623376713,
            "min": 0.7876552727763607,
            "max": 9.553261166104564
          },
          "common_valid_interval_speed_C": {
            "n": 221,
            "mean": 4.672264742647188,
            "median": 4.3420821543050465,
            "min": 0.9209144923276303,
            "max": 9.625006319021791
          },
          "non_goal_low_speed_30_ticks": {
            "N": 1,
            "C": 0
          },
          "efficiency_N": {
            "n": 102,
            "mean": 227.15019607843138,
            "median": 205.005,
            "min": 51.95,
            "max": 477.83
          },
          "efficiency_C": {
            "n": 101,
            "mean": 219.41930693069307,
            "median": 199.39,
            "min": 54.28,
            "max": 478.82
          }
        },
        "1222252": {
          "N": {
            "n": 221,
            "ds_mean": 96.78854298642534,
            "success": 210,
            "strict": 209,
            "fault": 2,
            "contact": 2
          },
          "C": {
            "n": 221,
            "ds_mean": 95.7735113122172,
            "success": 207,
            "strict": 206,
            "fault": 8,
            "contact": 8
          },
          "flips": {
            "success": {
              "00": 7,
              "01": 4,
              "10": 7,
              "11": 203
            },
            "strict": {
              "00": 8,
              "01": 4,
              "10": 7,
              "11": 202
            },
            "fault": {
              "00": 211,
              "01": 8,
              "10": 2,
              "11": 0
            }
          },
          "termination_matrix": [
            {
              "N": "contact_at_fault",
              "C": "goal_reached",
              "n": 2
            },
            {
              "N": "goal_reached",
              "C": "contact_at_fault",
              "n": 5
            },
            {
              "N": "goal_reached",
              "C": "goal_reached",
              "n": 202
            },
            {
              "N": "goal_reached",
              "C": "off_drivable",
              "n": 2
            },
            {
              "N": "off_drivable",
              "C": "contact_at_fault",
              "n": 3
            },
            {
              "N": "off_drivable",
              "C": "goal_reached",
              "n": 2
            },
            {
              "N": "off_drivable",
              "C": "off_drivable",
              "n": 5
            }
          ],
          "coarse_matrix": [
            {
              "N": "fault_contact",
              "C": "strict_success",
              "n": 2
            },
            {
              "N": "noncontact_nonstrict_success",
              "C": "noncontact_nonstrict_success",
              "n": 1
            },
            {
              "N": "noncontact_offroad",
              "C": "fault_contact",
              "n": 3
            },
            {
              "N": "noncontact_offroad",
              "C": "noncontact_offroad",
              "n": 4
            },
            {
              "N": "noncontact_offroad",
              "C": "strict_success",
              "n": 2
            },
            {
              "N": "strict_success",
              "C": "fault_contact",
              "n": 5
            },
            {
              "N": "strict_success",
              "C": "noncontact_offroad",
              "n": 2
            },
            {
              "N": "strict_success",
              "C": "strict_success",
              "n": 202
            }
          ],
          "fault_removed_destinations": {
            "strict_success": 2
          },
          "fault_added_origins": {
            "strict_success": 5,
            "noncontact_offroad": 3
          },
          "K_strict_deterioration": {
            "fault_contact": 5,
            "noncontact_offroad": 2
          },
          "endpoint_progress_N": {
            "n": 221,
            "mean": 96.97932126696833,
            "median": 100.0,
            "min": 13.33,
            "max": 100.0
          },
          "endpoint_progress_C": {
            "n": 221,
            "mean": 96.62475113122171,
            "median": 100.0,
            "min": 10.26,
            "max": 100.0
          },
          "comfort_N": {
            "n": 221,
            "mean": 0.9917705882352941,
            "median": 1.0,
            "min": 0.8,
            "max": 1.0
          },
          "comfort_C": {
            "n": 221,
            "mean": 0.9910742081447964,
            "median": 1.0,
            "min": 0.8,
            "max": 1.0
          },
          "end_N": {
            "n": 221,
            "mean": 252.91402714932127,
            "median": 246.0,
            "min": 47.0,
            "max": 643.0
          },
          "end_C": {
            "n": 221,
            "mean": 253.07239819004525,
            "median": 245.0,
            "min": 46.0,
            "max": 611.0
          },
          "common_valid_interval_speed_delta": {
            "n": 221,
            "mean": -0.04458835412285418,
            "median": -0.02036083669581977,
            "min": -2.2072919514650002,
            "max": 0.48374110692600886
          },
          "common_valid_interval_speed_N": {
            "n": 221,
            "mean": 4.688321785014776,
            "median": 4.434693604101545,
            "min": 0.7850036029578061,
            "max": 9.393140032821272
          },
          "common_valid_interval_speed_C": {
            "n": 221,
            "mean": 4.643733430891921,
            "median": 4.378506750359791,
            "min": 0.9054397074148891,
            "max": 9.618259072837796
          },
          "non_goal_low_speed_30_ticks": {
            "N": 0,
            "C": 0
          },
          "efficiency_N": {
            "n": 102,
            "mean": 224.8464705882353,
            "median": 214.14,
            "min": 52.51,
            "max": 479.46
          },
          "efficiency_C": {
            "n": 101,
            "mean": 217.69455445544554,
            "median": 199.35,
            "min": 54.84,
            "max": 475.93
          }
        }
      },
      "order_direction": {
        "positive_both": 4,
        "negative_both": 6,
        "opposite": 3
      }
    },
    "U": {
      "cases": 59,
      "sources": 26,
      "effect": {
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
        "contribution_to_full_ds": 0.11813749999999981
      },
      "orders": {
        "1222251": {
          "N": {
            "n": 59,
            "ds_mean": 46.76025423728814,
            "success": 15,
            "strict": 14,
            "fault": 29,
            "contact": 32
          },
          "C": {
            "n": 59,
            "ds_mean": 47.81764406779661,
            "success": 18,
            "strict": 16,
            "fault": 26,
            "contact": 30
          },
          "flips": {
            "success": {
              "00": 38,
              "01": 6,
              "10": 3,
              "11": 12
            },
            "strict": {
              "00": 40,
              "01": 5,
              "10": 3,
              "11": 11
            },
            "fault": {
              "00": 28,
              "01": 2,
              "10": 5,
              "11": 24
            }
          },
          "termination_matrix": [
            {
              "N": "contact_at_fault",
              "C": "contact_at_fault",
              "n": 24
            },
            {
              "N": "contact_at_fault",
              "C": "goal_reached",
              "n": 3
            },
            {
              "N": "contact_at_fault",
              "C": "off_drivable",
              "n": 2
            },
            {
              "N": "contact_not_at_fault",
              "C": "contact_not_at_fault",
              "n": 3
            },
            {
              "N": "goal_reached",
              "C": "contact_at_fault",
              "n": 1
            },
            {
              "N": "goal_reached",
              "C": "goal_reached",
              "n": 11
            },
            {
              "N": "goal_reached",
              "C": "off_drivable",
              "n": 3
            },
            {
              "N": "off_drivable",
              "C": "contact_at_fault",
              "n": 1
            },
            {
              "N": "off_drivable",
              "C": "contact_not_at_fault",
              "n": 1
            },
            {
              "N": "off_drivable",
              "C": "goal_reached",
              "n": 2
            },
            {
              "N": "off_drivable",
              "C": "off_drivable",
              "n": 8
            }
          ],
          "coarse_matrix": [
            {
              "N": "fault_contact",
              "C": "fault_contact",
              "n": 24
            },
            {
              "N": "fault_contact",
              "C": "noncontact_nonstrict_success",
              "n": 1
            },
            {
              "N": "fault_contact",
              "C": "noncontact_offroad",
              "n": 1
            },
            {
              "N": "fault_contact",
              "C": "strict_success",
              "n": 3
            },
            {
              "N": "noncontact_nonstrict_success",
              "C": "noncontact_nonstrict_success",
              "n": 1
            },
            {
              "N": "noncontact_offroad",
              "C": "fault_contact",
              "n": 1
            },
            {
              "N": "noncontact_offroad",
              "C": "noncontact_offroad",
              "n": 7
            },
            {
              "N": "noncontact_offroad",
              "C": "other_contact",
              "n": 1
            },
            {
              "N": "noncontact_offroad",
              "C": "strict_success",
              "n": 2
            },
            {
              "N": "other:goal_reached",
              "C": "noncontact_offroad",
              "n": 1
            },
            {
              "N": "other_contact",
              "C": "other_contact",
              "n": 3
            },
            {
              "N": "strict_success",
              "C": "fault_contact",
              "n": 1
            },
            {
              "N": "strict_success",
              "C": "noncontact_offroad",
              "n": 2
            },
            {
              "N": "strict_success",
              "C": "strict_success",
              "n": 11
            }
          ],
          "fault_removed_destinations": {
            "strict_success": 3,
            "noncontact_nonstrict_success": 1,
            "noncontact_offroad": 1
          },
          "fault_added_origins": {
            "noncontact_offroad": 1,
            "strict_success": 1
          },
          "K_strict_deterioration": {},
          "endpoint_progress_N": {
            "n": 59,
            "mean": 54.00305084745763,
            "median": 48.46,
            "min": 0.0,
            "max": 100.0
          },
          "endpoint_progress_C": {
            "n": 59,
            "mean": 53.67322033898305,
            "median": 45.41,
            "min": 0.0,
            "max": 100.0
          },
          "comfort_N": {
            "n": 58,
            "mean": 0.9324172413793104,
            "median": 1.0,
            "min": 0.0,
            "max": 1.0
          },
          "comfort_C": {
            "n": 58,
            "mean": 0.9168568965517241,
            "median": 1.0,
            "min": 0.0,
            "max": 1.0
          },
          "end_N": {
            "n": 59,
            "mean": 184.89830508474577,
            "median": 187.0,
            "min": 20.0,
            "max": 509.0
          },
          "end_C": {
            "n": 59,
            "mean": 180.32203389830508,
            "median": 189.0,
            "min": 20.0,
            "max": 432.0
          },
          "common_valid_interval_speed_delta": {
            "n": 59,
            "mean": -0.0467663961752746,
            "median": -0.03480956990511699,
            "min": -0.7668400649078577,
            "max": 0.47320450814724385
          },
          "common_valid_interval_speed_N": {
            "n": 59,
            "mean": 4.463140561379681,
            "median": 4.0469453256220955,
            "min": 0.8556032995594881,
            "max": 9.60209741567572
          },
          "common_valid_interval_speed_C": {
            "n": 59,
            "mean": 4.416374165204406,
            "median": 4.050702809449285,
            "min": 0.7127631973305073,
            "max": 9.837974693626165
          },
          "non_goal_low_speed_30_ticks": {
            "N": 1,
            "C": 1
          },
          "efficiency_N": {
            "n": 27,
            "mean": 179.8759259259259,
            "median": 150.27,
            "min": 49.41,
            "max": 360.29
          },
          "efficiency_C": {
            "n": 28,
            "mean": 183.165,
            "median": 170.505,
            "min": 39.11,
            "max": 361.67
          }
        },
        "1222252": {
          "N": {
            "n": 59,
            "ds_mean": 49.23349152542373,
            "success": 18,
            "strict": 17,
            "fault": 27,
            "contact": 31
          },
          "C": {
            "n": 59,
            "ds_mean": 49.29740677966102,
            "success": 17,
            "strict": 15,
            "fault": 26,
            "contact": 30
          },
          "flips": {
            "success": {
              "00": 35,
              "01": 6,
              "10": 7,
              "11": 11
            },
            "strict": {
              "00": 37,
              "01": 5,
              "10": 7,
              "11": 10
            },
            "fault": {
              "00": 27,
              "01": 5,
              "10": 6,
              "11": 21
            }
          },
          "termination_matrix": [
            {
              "N": "contact_at_fault",
              "C": "contact_at_fault",
              "n": 21
            },
            {
              "N": "contact_at_fault",
              "C": "goal_reached",
              "n": 5
            },
            {
              "N": "contact_at_fault",
              "C": "off_drivable",
              "n": 1
            },
            {
              "N": "contact_not_at_fault",
              "C": "contact_at_fault",
              "n": 1
            },
            {
              "N": "contact_not_at_fault",
              "C": "contact_not_at_fault",
              "n": 3
            },
            {
              "N": "goal_reached",
              "C": "contact_at_fault",
              "n": 2
            },
            {
              "N": "goal_reached",
              "C": "contact_not_at_fault",
              "n": 1
            },
            {
              "N": "goal_reached",
              "C": "goal_reached",
              "n": 11
            },
            {
              "N": "goal_reached",
              "C": "off_drivable",
              "n": 3
            },
            {
              "N": "off_drivable",
              "C": "contact_at_fault",
              "n": 2
            },
            {
              "N": "off_drivable",
              "C": "off_drivable",
              "n": 9
            }
          ],
          "coarse_matrix": [
            {
              "N": "fault_contact",
              "C": "fault_contact",
              "n": 21
            },
            {
              "N": "fault_contact",
              "C": "noncontact_nonstrict_success",
              "n": 1
            },
            {
              "N": "fault_contact",
              "C": "strict_success",
              "n": 5
            },
            {
              "N": "noncontact_nonstrict_success",
              "C": "noncontact_nonstrict_success",
              "n": 1
            },
            {
              "N": "noncontact_offroad",
              "C": "fault_contact",
              "n": 2
            },
            {
              "N": "noncontact_offroad",
              "C": "noncontact_offroad",
              "n": 8
            },
            {
              "N": "other_contact",
              "C": "fault_contact",
              "n": 1
            },
            {
              "N": "other_contact",
              "C": "other_contact",
              "n": 3
            },
            {
              "N": "strict_success",
              "C": "fault_contact",
              "n": 2
            },
            {
              "N": "strict_success",
              "C": "noncontact_offroad",
              "n": 3
            },
            {
              "N": "strict_success",
              "C": "other:goal_reached",
              "n": 1
            },
            {
              "N": "strict_success",
              "C": "other_contact",
              "n": 1
            },
            {
              "N": "strict_success",
              "C": "strict_success",
              "n": 10
            }
          ],
          "fault_removed_destinations": {
            "strict_success": 5,
            "noncontact_nonstrict_success": 1
          },
          "fault_added_origins": {
            "strict_success": 2,
            "noncontact_offroad": 2,
            "other_contact": 1
          },
          "K_strict_deterioration": {},
          "endpoint_progress_N": {
            "n": 59,
            "mean": 55.184576271186444,
            "median": 48.46,
            "min": 0.0,
            "max": 100.0
          },
          "endpoint_progress_C": {
            "n": 59,
            "mean": 55.53135593220339,
            "median": 52.17,
            "min": 0.0,
            "max": 100.0
          },
          "comfort_N": {
            "n": 58,
            "mean": 0.9324172413793104,
            "median": 1.0,
            "min": 0.0,
            "max": 1.0
          },
          "comfort_C": {
            "n": 58,
            "mean": 0.9195568965517241,
            "median": 1.0,
            "min": 0.0,
            "max": 1.0
          },
          "end_N": {
            "n": 59,
            "mean": 184.91525423728814,
            "median": 186.0,
            "min": 20.0,
            "max": 500.0
          },
          "end_C": {
            "n": 59,
            "mean": 185.864406779661,
            "median": 194.0,
            "min": 20.0,
            "max": 454.0
          },
          "common_valid_interval_speed_delta": {
            "n": 59,
            "mean": -0.048946867903574096,
            "median": -0.022079766955139354,
            "min": -0.789767406139199,
            "max": 0.4283444156896797
          },
          "common_valid_interval_speed_N": {
            "n": 59,
            "mean": 4.447072085783929,
            "median": 4.110067715610908,
            "min": 0.8601233033436495,
            "max": 9.498299648985267
          },
          "common_valid_interval_speed_C": {
            "n": 59,
            "mean": 4.398125217880355,
            "median": 4.035587573504596,
            "min": 0.7353941375649392,
            "max": 9.8042135797441
          },
          "non_goal_low_speed_30_ticks": {
            "N": 1,
            "C": 1
          },
          "efficiency_N": {
            "n": 27,
            "mean": 182.45111111111112,
            "median": 170.11,
            "min": 51.07,
            "max": 358.64
          },
          "efficiency_C": {
            "n": 28,
            "mean": 184.46821428571428,
            "median": 155.24,
            "min": 40.16,
            "max": 361.96
          }
        }
      },
      "order_direction": {
        "positive_both": 11,
        "negative_both": 10,
        "opposite": 9
      }
    },
    "full": {
      "cases": 280,
      "sources": 43,
      "effect": {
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
        "contribution_to_full_ds": -0.4197196428571431
      },
      "orders": {
        "1222251": {
          "N": {
            "n": 280,
            "ds_mean": 86.46234285714286,
            "success": 227,
            "strict": 224,
            "fault": 32,
            "contact": 35
          },
          "C": {
            "n": 280,
            "ds_mean": 86.41058571428572,
            "success": 228,
            "strict": 225,
            "fault": 32,
            "contact": 36
          },
          "flips": {
            "success": {
              "00": 41,
              "01": 12,
              "10": 11,
              "11": 216
            },
            "strict": {
              "00": 45,
              "01": 11,
              "10": 10,
              "11": 214
            },
            "fault": {
              "00": 240,
              "01": 8,
              "10": 8,
              "11": 24
            }
          },
          "termination_matrix": [
            {
              "N": "contact_at_fault",
              "C": "contact_at_fault",
              "n": 24
            },
            {
              "N": "contact_at_fault",
              "C": "goal_reached",
              "n": 6
            },
            {
              "N": "contact_at_fault",
              "C": "off_drivable",
              "n": 2
            },
            {
              "N": "contact_not_at_fault",
              "C": "contact_not_at_fault",
              "n": 3
            },
            {
              "N": "goal_reached",
              "C": "contact_at_fault",
              "n": 6
            },
            {
              "N": "goal_reached",
              "C": "goal_reached",
              "n": 214
            },
            {
              "N": "goal_reached",
              "C": "off_drivable",
              "n": 5
            },
            {
              "N": "off_drivable",
              "C": "contact_at_fault",
              "n": 2
            },
            {
              "N": "off_drivable",
              "C": "contact_not_at_fault",
              "n": 1
            },
            {
              "N": "off_drivable",
              "C": "goal_reached",
              "n": 5
            },
            {
              "N": "off_drivable",
              "C": "off_drivable",
              "n": 12
            }
          ],
          "coarse_matrix": [
            {
              "N": "fault_contact",
              "C": "fault_contact",
              "n": 24
            },
            {
              "N": "fault_contact",
              "C": "noncontact_nonstrict_success",
              "n": 1
            },
            {
              "N": "fault_contact",
              "C": "noncontact_offroad",
              "n": 1
            },
            {
              "N": "fault_contact",
              "C": "strict_success",
              "n": 6
            },
            {
              "N": "noncontact_nonstrict_success",
              "C": "fault_contact",
              "n": 1
            },
            {
              "N": "noncontact_nonstrict_success",
              "C": "noncontact_nonstrict_success",
              "n": 2
            },
            {
              "N": "noncontact_offroad",
              "C": "fault_contact",
              "n": 1
            },
            {
              "N": "noncontact_offroad",
              "C": "noncontact_offroad",
              "n": 10
            },
            {
              "N": "noncontact_offroad",
              "C": "other_contact",
              "n": 1
            },
            {
              "N": "noncontact_offroad",
              "C": "strict_success",
              "n": 5
            },
            {
              "N": "other:goal_reached",
              "C": "noncontact_offroad",
              "n": 1
            },
            {
              "N": "other_contact",
              "C": "other_contact",
              "n": 3
            },
            {
              "N": "strict_success",
              "C": "fault_contact",
              "n": 6
            },
            {
              "N": "strict_success",
              "C": "noncontact_offroad",
              "n": 4
            },
            {
              "N": "strict_success",
              "C": "strict_success",
              "n": 214
            }
          ],
          "fault_removed_destinations": {
            "strict_success": 6,
            "noncontact_nonstrict_success": 1,
            "noncontact_offroad": 1
          },
          "fault_added_origins": {
            "strict_success": 6,
            "noncontact_nonstrict_success": 1,
            "noncontact_offroad": 1
          },
          "K_strict_deterioration": {},
          "endpoint_progress_N": {
            "n": 280,
            "mean": 88.20957142857142,
            "median": 100.0,
            "min": 0.0,
            "max": 100.0
          },
          "endpoint_progress_C": {
            "n": 280,
            "mean": 88.06496428571428,
            "median": 100.0,
            "min": 0.0,
            "max": 100.0
          },
          "comfort_N": {
            "n": 279,
            "mean": 0.9806250896057348,
            "median": 1.0,
            "min": 0.0,
            "max": 1.0
          },
          "comfort_C": {
            "n": 279,
            "mean": 0.9741003584229391,
            "median": 1.0,
            "min": 0.0,
            "max": 1.0
          },
          "end_N": {
            "n": 280,
            "mean": 238.28214285714284,
            "median": 241.0,
            "min": 20.0,
            "max": 664.0
          },
          "end_C": {
            "n": 280,
            "mean": 237.55,
            "median": 238.5,
            "min": 20.0,
            "max": 569.0
          },
          "common_valid_interval_speed_delta": {
            "n": 280,
            "mean": -0.045730288155916725,
            "median": -0.009890843276193589,
            "min": -3.1101944962538233,
            "max": 0.47320450814724385
          },
          "common_valid_interval_speed_N": {
            "n": 280,
            "mean": 4.664075230556233,
            "median": 4.372986840959969,
            "min": 0.7876552727763607,
            "max": 9.60209741567572
          },
          "common_valid_interval_speed_C": {
            "n": 280,
            "mean": 4.6183449424003165,
            "median": 4.299800650435656,
            "min": 0.7127631973305073,
            "max": 9.837974693626165
          },
          "non_goal_low_speed_30_ticks": {
            "N": 2,
            "C": 1
          },
          "efficiency_N": {
            "n": 129,
            "mean": 217.25558139534883,
            "median": 196.84,
            "min": 49.41,
            "max": 477.83
          },
          "efficiency_C": {
            "n": 129,
            "mean": 211.5501550387597,
            "median": 191.04,
            "min": 39.11,
            "max": 478.82
          }
        },
        "1222252": {
          "N": {
            "n": 280,
            "ds_mean": 86.76801428571429,
            "success": 228,
            "strict": 226,
            "fault": 29,
            "contact": 33
          },
          "C": {
            "n": 280,
            "ds_mean": 85.98033214285714,
            "success": 224,
            "strict": 221,
            "fault": 34,
            "contact": 38
          },
          "flips": {
            "success": {
              "00": 42,
              "01": 10,
              "10": 14,
              "11": 214
            },
            "strict": {
              "00": 45,
              "01": 9,
              "10": 14,
              "11": 212
            },
            "fault": {
              "00": 238,
              "01": 13,
              "10": 8,
              "11": 21
            }
          },
          "termination_matrix": [
            {
              "N": "contact_at_fault",
              "C": "contact_at_fault",
              "n": 21
            },
            {
              "N": "contact_at_fault",
              "C": "goal_reached",
              "n": 7
            },
            {
              "N": "contact_at_fault",
              "C": "off_drivable",
              "n": 1
            },
            {
              "N": "contact_not_at_fault",
              "C": "contact_at_fault",
              "n": 1
            },
            {
              "N": "contact_not_at_fault",
              "C": "contact_not_at_fault",
              "n": 3
            },
            {
              "N": "goal_reached",
              "C": "contact_at_fault",
              "n": 7
            },
            {
              "N": "goal_reached",
              "C": "contact_not_at_fault",
              "n": 1
            },
            {
              "N": "goal_reached",
              "C": "goal_reached",
              "n": 213
            },
            {
              "N": "goal_reached",
              "C": "off_drivable",
              "n": 5
            },
            {
              "N": "off_drivable",
              "C": "contact_at_fault",
              "n": 5
            },
            {
              "N": "off_drivable",
              "C": "goal_reached",
              "n": 2
            },
            {
              "N": "off_drivable",
              "C": "off_drivable",
              "n": 14
            }
          ],
          "coarse_matrix": [
            {
              "N": "fault_contact",
              "C": "fault_contact",
              "n": 21
            },
            {
              "N": "fault_contact",
              "C": "noncontact_nonstrict_success",
              "n": 1
            },
            {
              "N": "fault_contact",
              "C": "strict_success",
              "n": 7
            },
            {
              "N": "noncontact_nonstrict_success",
              "C": "noncontact_nonstrict_success",
              "n": 2
            },
            {
              "N": "noncontact_offroad",
              "C": "fault_contact",
              "n": 5
            },
            {
              "N": "noncontact_offroad",
              "C": "noncontact_offroad",
              "n": 12
            },
            {
              "N": "noncontact_offroad",
              "C": "strict_success",
              "n": 2
            },
            {
              "N": "other_contact",
              "C": "fault_contact",
              "n": 1
            },
            {
              "N": "other_contact",
              "C": "other_contact",
              "n": 3
            },
            {
              "N": "strict_success",
              "C": "fault_contact",
              "n": 7
            },
            {
              "N": "strict_success",
              "C": "noncontact_offroad",
              "n": 5
            },
            {
              "N": "strict_success",
              "C": "other:goal_reached",
              "n": 1
            },
            {
              "N": "strict_success",
              "C": "other_contact",
              "n": 1
            },
            {
              "N": "strict_success",
              "C": "strict_success",
              "n": 212
            }
          ],
          "fault_removed_destinations": {
            "strict_success": 7,
            "noncontact_nonstrict_success": 1
          },
          "fault_added_origins": {
            "strict_success": 7,
            "noncontact_offroad": 5,
            "other_contact": 1
          },
          "K_strict_deterioration": {},
          "endpoint_progress_N": {
            "n": 280,
            "mean": 88.17257142857143,
            "median": 100.0,
            "min": 0.0,
            "max": 100.0
          },
          "endpoint_progress_C": {
            "n": 280,
            "mean": 87.96578571428572,
            "median": 100.0,
            "min": 0.0,
            "max": 100.0
          },
          "comfort_N": {
            "n": 279,
            "mean": 0.9794318996415771,
            "median": 1.0,
            "min": 0.0,
            "max": 1.0
          },
          "comfort_C": {
            "n": 279,
            "mean": 0.9762068100358423,
            "median": 1.0,
            "min": 0.0,
            "max": 1.0
          },
          "end_N": {
            "n": 280,
            "mean": 238.5857142857143,
            "median": 240.5,
            "min": 20.0,
            "max": 643.0
          },
          "end_C": {
            "n": 280,
            "mean": 238.91071428571428,
            "median": 240.0,
            "min": 20.0,
            "max": 611.0
          },
          "common_valid_interval_speed_delta": {
            "n": 280,
            "mean": -0.04550675524093445,
            "median": -0.02205082348075791,
            "min": -2.2072919514650002,
            "max": 0.48374110692600886
          },
          "common_valid_interval_speed_N": {
            "n": 280,
            "mean": 4.637487026962561,
            "median": 4.350718561725657,
            "min": 0.7850036029578061,
            "max": 9.498299648985267
          },
          "common_valid_interval_speed_C": {
            "n": 280,
            "mean": 4.591980271721627,
            "median": 4.3415977222355,
            "min": 0.7353941375649392,
            "max": 9.8042135797441
          },
          "non_goal_low_speed_30_ticks": {
            "N": 1,
            "C": 1
          },
          "efficiency_N": {
            "n": 129,
            "mean": 215.97302325581396,
            "median": 195.34,
            "min": 51.07,
            "max": 479.46
          },
          "efficiency_C": {
            "n": 129,
            "mean": 210.48263565891472,
            "median": 194.48,
            "min": 40.16,
            "max": 475.93
          }
        }
      },
      "order_direction": {
        "positive_both": 15,
        "negative_both": 16,
        "opposite": 12
      }
    }
  },
  "exposure": {
    "1222251": {
      "N": {
        "roles": {
          "repair": 13782,
          "retain": 9000,
          "prefix": 1218
        },
        "target_positions": 8694,
        "unique_decisions": 301,
        "repeat_quantiles": {
          "0": 2.0,
          "0.25": 12.0,
          "0.5": 24.0,
          "0.75": 36.0,
          "0.9": 51.0,
          "1": 133.0
        },
        "effective_samples": 174.16446461900043,
        "span_exposure": {
          "first": 8037,
          "middle": 600,
          "last": 57
        }
      },
      "C": {
        "roles": {
          "repair": 13782,
          "retain": 9000,
          "prefix": 1218
        },
        "target_positions": 8694,
        "unique_decisions": 45,
        "repeat_quantiles": {
          "0": 93.0,
          "0.25": 98.0,
          "0.5": 109.0,
          "0.75": 290.0,
          "0.9": 326.0,
          "1": 327.0
        },
        "effective_samples": 35.506451094661465,
        "span_exposure": {
          "outside": 2009,
          "first": 6685
        }
      }
    },
    "1222252": {
      "N": {
        "roles": {
          "repair": 13709,
          "prefix": 1291,
          "retain": 9000
        },
        "target_positions": 8660,
        "unique_decisions": 301,
        "repeat_quantiles": {
          "0": 2.0,
          "0.25": 13.0,
          "0.5": 23.0,
          "0.75": 34.0,
          "0.9": 54.0,
          "1": 135.0
        },
        "effective_samples": 174.4570577835675,
        "span_exposure": {
          "first": 7975,
          "middle": 623,
          "last": 62
        }
      },
      "C": {
        "roles": {
          "repair": 13709,
          "prefix": 1291,
          "retain": 9000
        },
        "target_positions": 8660,
        "unique_decisions": 45,
        "repeat_quantiles": {
          "0": 94.0,
          "0.25": 96.0,
          "0.5": 109.0,
          "0.75": 288.0,
          "0.9": 326.0,
          "1": 326.0
        },
        "effective_samples": 35.52569748141187,
        "span_exposure": {
          "first": 6660,
          "outside": 2000
        }
      }
    }
  },
  "contribution_sum": -0.41971964285714297,
  "safety_passage_diagnosis": {
    "conditions": [
      {
        "order": "1222251",
        "fault_decreased": true,
        "strict_destinations": 3,
        "incomplete_destinations": 0,
        "progress_decreased": true
      },
      {
        "order": "1222252",
        "fault_decreased": true,
        "strict_destinations": 5,
        "incomplete_destinations": 0,
        "progress_decreased": true
      }
    ],
    "label": "部分实际恢复"
  }
}
```


旧公开计数、双向翻转及来源区间的数值对照见 reconciliation.json。K 的独立判断：旧成功退化与责任接触同时增加：保持能力风险线索，不能唯一归因为遗忘。
