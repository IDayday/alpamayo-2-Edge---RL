# Student Value 研究归档

[综合报告](FINAL.md) · [预定协议](../PROTOCOL.md) · [方法](../METHODS.md) · [实现与运行入口](../scripts/README.md)

全流程已结束。正式训练及闭环回合只在预设条件满足后执行。研究阶段、节点与资源统计采用不同单位。每次 3,000 步只属于一个新训练头。共 22 个新头、66,000 次更新。两位学生共 384 个校准回合，三批开发评测共 8,960 个回合。

| 研究问题 | 主要记录 |
|---|---|
| 哪些估值可实际计算 | [S1](S1/REPORT.md) · [论文适配差异](S1/ADAPTATION.md) · [使用条件](S1/applicability.md) · [分支原分](S1/estimation/scores.csv) |
| 修复机会和选样的独立作用 | [S2](S2/REPORT.md) · [事前分配](S2/frozen/assignments.csv) · [原生回合](S2/native/episodes.csv) · [配对估计](S2/analysis/contrasts.json) |
| 场内中心化、保持和应用资格 | [S3](S3/REPORT.md) · [原生回合](S3/native/episodes.csv) · [应用判据](S3/decision.json) · [同权重跨批变化](S3/analysis/repeated_head_cases.csv) |
| 学生与分配是否匹配 | [S4](S4/REPORT.md) · [交叉来源](S4/DESIGN_NOTES.md) · [原生回合](S4/native/episodes.csv) · [分组贡献](S4/analysis/paired_strata.csv) |
| 示范是否依赖额外信息 | [S5](S5/REPORT.md) · [配对表](S5/factors/information_pairs.csv) · [留出决策](S5/factors/information.csv) · [操纵检验](S5/frozen/manipulation.json) |
| 是否进入生成与独立确认 | [S6](S6/REPORT.md) · [原始面板角色](S1/split/roles.json) · [另行登记的开发名单](external/trace300/README.md) |

[父模型与更新预算](TRAINING.md) · [节点状态](ledger.json) · [运行进度](progress.md) · [预算](budget.csv) · [资源使用](resources.csv) · [设备时数](device_time.json) · [技术恢复](S1/recovery.md)

逐步记录按阶段保存在 training 目录。单场评分、事件和指标以原生终点为准。模型、优化器、场景键、环境绑定、传感器输入和大型特征缓存保留在私有工作区。
