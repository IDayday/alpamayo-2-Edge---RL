# 最终研究判定

延长短时介入在固定时长对照中获得复现支持。 改变介入时刻：未达到事前机制复现门，不能推广。 发现 13 场，复现 8 场、8 条来源。 换专家协同：未达到事前机制复现门，不能推广。 发现 0 场，复现 0 场、0 条来源。 训练后自主收益：未达到预定应用门。

1. **不同时刻介入的独立修复价值**　介入时刻：未达到事前机制复现门，不能推广。 发现 13 场，复现 8 场、8 条来源。 介入时长：支持本轮限定对照中的独立增量。 发现 8 场，复现 6 场、5 条来源。

2. **不同专家协同的独立增量**　未达到事前机制复现门，不能推广。 发现 0 场，复现 0 场、0 条来源。 结论只涉及事前指定的异族专家对。

3. **交还学生后再次纠偏的必要性**　未达到事前机制复现门，不能推广。 发现 3 场，复现 2 场、2 条来源。 连续对照同时改变第二次介入时刻，不能只归因于学生动作本身。

4. **反馈监督是否优于完整示范 N**　目标域局部门未通过。未达到预定全量应用门。 风险否决及目标域效应见配对判定。

5. **是否优于普通学生状态专家标注**　未测，普通标注组未获准或本轮未进入自主训练。

6. **哪些假设得到支持或需要放弃**　{"hypotheses": {"H3a": "未测", "H3b": "未测", "H3c": "未决"}, "gates": {"S": {"discovered": 29, "sources": 17, "confirmed": 21, "confirmed_sources": 13, "pass_gate": true, "coverage_threshold": 6, "source_threshold": 4, "repeat_fraction": [2, 3], "confirmed_source_threshold": 3}, "R": {"discovered": 5, "sources": 3, "confirmed": 4, "confirmed_sources": 3, "pass_gate": false, "coverage_threshold": 6, "source_threshold": 4, "repeat_fraction": [2, 3], "confirmed_source_threshold": 3}}} 不以证据未决冒充反证，也不追加试验获得正结果。

7. **保留组件与唯一后续方向**　保留 N。定位预注册组别中的责任接触、严格成功和监督冲突。

固定主要对照 C-N 的配对数值如下；判定使用原始精度，不根据显示舍入修改阈值。修复与丢失分解、双向翻转及其他场景贡献见同目录的聚合表。

```json
{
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
}
```

实际新增计算与恢复尝试记录如下。

```json
{
  "physical_completed": 1458,
  "technical_attempts": 73,
  "flows": {
    "d": 1344,
    "v": 114
  },
  "new_heads": 2,
  "updates": 6000,
  "autonomous_episodes": 1120,
  "resident_reserved_gpu_hours_union": 65.23075509640906,
  "allocated_gpu_hours_union": 66.7986924101909,
  "effective_optimizer_updates": 6000,
  "optimizer_update_records": 6000,
  "new_control_labels": 45,
  "existing_observation_features_reused": 9,
  "actual_observations_requiring_native_capture": 36,
  "unchanged_training_feature_references": 1103,
  "reused_parent_heads": 1,
  "reused_N_endpoints": 2,
  "resource_scope": "per-device union of resident, model-feature and training allocation windows, including initialization and waiting; not measured compute utilization. The separate original two-example native forward has no precise allocation duration.",
  "runtime_fixes": [
    {
      "time": 1798470844.2032266,
      "issue": "startup clock shadowed resource expiry; residents exited before accepting any validation task",
      "scope": "service startup only; no validation results produced",
      "resolution": "distinct startup_end and grant deadline; fixed-input regression added"
    },
    {
      "time": 1798471231.0026677,
      "event": "renderer_compat_restore",
      "restored_tasks": 20
    },
    {
      "time": 1798471437.0607824,
      "event": "renderer_selection_refined",
      "detail": "CUDA forward compatibility required only on the older-driver worker; current-driver host retains native renderer. No scored result invalidated."
    },
    {
      "time": 1798471800.9277425,
      "event": "warmup_control_context",
      "detail": "At the initial frame 8 only, the preceding replay has no tracker command and the actual uncalled controller starts at zero steering. Other missing controller states remain errors. Completed valid labels retained."
    }
  ]
}
```

完整逐帧、逐回合和训练记录留在私有工作区。C/N 对照同时改变干预位置、可见状态和独特标签覆盖，估计整套监督替换的效果，不能唯一归因为示范更短。普通标注 B 未测时，不主张超过该替代。结论仅针对本轮 NavSafe 开发道路、RC102 学生、固定专家对及固定缓存下末五层的 3,000 步配方，不外推独立道路、其他学生或全网络训练。达到预定停止条件后不启动新路线。
