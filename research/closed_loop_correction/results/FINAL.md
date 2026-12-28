# 最终研究判定

## 已完成工作与正式对照

本轮结论是**保留 N，不用单段监督 C 替换 N**。较长的短时介入在固定时长对照中取得学生接续的复现证据；改变介入时刻、换专家互补与间隔交还的独有作用未达到各自预定门。训练后，C 没有取得稳定的目标域或全量自主优势，并触发旧成功保持与安全否决。辅助接续有效与训练后自主能力提升是两个不同问题。

R 组的五场、三条来源没有达到六场、四条来源的训练覆盖门，因此本轮按协议只执行单段 C/N 路线。D、B 的教学比较未测，不能将覆盖不足解释为这些方法无效，也不追加试验以达到门槛。

固定 29 场单段组全部进入监督替换，未按独立流中通过的 21 场再筛选。C 的两个训练顺序为 1222251、1222252，各从 RC102/u10000 新初始化并完成 3,000 步，原 N 的两个物理终点直接复用。训练槽位、前缀、保留、有效掩码与全局八槽分母保持原合同。正式评测为四个端点各 280 场，共 1,120 个回合及 560 个同通道配对块。

| 端点 | 平均 DS | U 修复 | K 丢失 | 官方成功 | 严格成功 | 责任接触 |
|---|---:|---:|---:|---:|---:|---:|
| N_1222251 | 86.462 | 15 | 9 | 227 | 224 | 32 |
| C_1222251 | 86.411 | 18 | 11 | 228 | 225 | 32 |
| N_1222252 | 86.768 | 18 | 11 | 228 | 226 | 29 |
| C_1222252 | 85.980 | 17 | 14 | 224 | 221 | 34 |

## 预定判据与不确定性

C−N 的全量平均 ΔDS 为 −0.420，按 43 条来源整组重采样得到 95% 区间 [−2.431, 1.618]；两顺序分别为 −0.052、−0.788，均未满足正差要求。该区间不能证明等效，也尚未排除 +1 的有用收益；N−C 同样没有通过反向 Use。故总体 DS 优势问题记为未决，不能称为显著反向获胜。

目标域 T 的平均 ΔDS 为 −1.274，95% 区间 [−14.642, 12.629]。目标修复分别变化 +2、−1，平均 +0.5；目标责任接触平均减少 2，但缺少稳定的 DS 正差，Local(C,N;T) 未过。不能仅凭某一计数改善认定教学增益成立。

安全判定有明确的否决事实：全量严格成功平均减少 2、责任接触增加 2.5；K 旧成功丢失两顺序分别增加 2、3，K 责任接触分别增加 3、6；第二个顺序的 U 修复减少 1。按事前规则保留 N，不以 DS 区间宽而忽略这些否决项。

## 收益与损失来自哪里

下表的差值先对两顺序配对，再平均；计数不是发生率。贡献仅对四个互斥组相加，不再重复累加 U 或全量。

| 互斥域 | 场景数 | 平均 ΔDS | 对全量 ΔDS 的贡献 | 官方成功差 | 严格成功差 | 责任接触差 |
|---|---:|---:|---:|---:|---:|---:|
| T | 29 | -1.274 | -0.132 | +0.5 | +0.5 | -2.0 |
| M∖T | 17 | -0.415 | -0.025 | +0.0 | +0.0 | +1.0 |
| U∖M | 13 | 5.929 | 0.275 | +0.5 | -0.5 | -1.0 |
| K | 221 | -0.681 | -0.538 | -2.5 | -2.0 | +4.5 |

U 总体平均新增修复 +1，仍不足以抵消 K 平均多丢失的 2.5 个旧成功，因此全量官方成功平均减少 1.5。未直接改标签的 U∖M 出现正向 DS 变化，但同时严格成功减少，且不能将这类变化全部归因为新教学的迁移。K 的负贡献是全量下降的主要组成。若其他域完全不变，仅靠 29 场 T 贡献全量 +1，需要 T 平均增加约 9.655 DS；本轮未观察到这种量级的目标增益。

## 假设、保留组件与终止

- 时长组件在固定辅助接续对照中得到支持；介入时刻没有达到复现比例门。
- W 没有合格代表；I 仅复现两场、两条来源，未过机制门。反复交还与多专家协同的教学价值仍缺训练证据。
- H3a、H3b 未测；H3c 的正向优势未获支持，整体 DS 证据未决，但应用因风险否决而不获准。
- 保留 N；短时辅助组件只保留其已测的接续价值，不推广为训练或部署收益。本轮不扩充纠偏次数，不追加种子、模型或场景。

唯一优先的后续科学问题是：在同曝光和原保留合同下，为什么这次监督替换仍引起 K 域的严格成功丢失和责任接触增加。当前证据已经定位到旧能力保持问题，但尚不能在监督冲突、状态覆盖变化、参数耦合或固定缓存近似之间作因果归因。该方向仅写入结题，不启动新实验。

结论仅限这批开发道路、RC102 学生、两个固定训练顺序及末五层 3,000 步配方。G3 只测既定动作流；独立道路、新动作流、其他学生和全网络训练的泛化均未测。C/N 同时改变监督的介入位置、专家可见状态和独特标签覆盖，不能把结果唯一归因于示范更短。

## 实际成本与复用

新增两头、6,000 次有效更新；有效物理仿真 1,458 次，其中发现 224、独立流验证 114、正式自主评测 1,120。干预阶段保留 73 次技术重试，正式自主评测没有重试，训练未重复。

复用 RC102 父头和两个 N 终点；沿用 1,103 个未改动的训练特征引用。45 个新控制标签中，9 个使用已有观测特征，36 个对真实观测作必要的原生前向。未重建 A 库或重训既有等价模型。

逐设备分配窗口合并约 66.799 GPU·h，包括初始化和等待，不能等同为纯 GPU 计算时长；额外两例原生合同前向没有精确分配时长。资源监测为 600 秒离散快照，不证明连续平均利用率。完整逐帧、逐回合、训练日志、断点与失败尝试留在私有工作区。

## 七项问题及机器判定原始数值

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
