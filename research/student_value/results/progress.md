# Student Value 研究进度

2026-12-27 07:59:28 UTC

- BANK · done　固定 RC102、原 joint、A 库与初始分组。
- ENGINE · done　适配 A 配方、配对分析、单策略原生评测、租约和双路恢复。
- SPLIT · done　D 按 drive 交叉校准。WorldEngine 只作历史外域复核。
- PROBE · done　A 完成校准、行为梯度和固定菜单计算。
- SCORES · done　已按折冻结分数、稳定性和匹配随机流。
- S1 · advance　主基线 FM 达到预设可辨识门槛。
- L2 · done　L2 已冻结配方、方向、别名和分块评测。
- FACTORS · done　按优先级确定 information，共 12 个配对。
- STUDENTS · done　B 完成校准、行为梯度和固定菜单计算。
- E2 · done　已归档训练、原生面板和配对估计。
- S2 · inconclusive　未建立主估计器同时优于匹配随机和最近示范的证据。 沿用 S1 预定修正进入 L3，不追加搜索。
- L3 · done　L3 已冻结配方、方向、别名和分块评测。

节点用量按实际派发和已提交的断点统计。

- PROBE　完成训练 0 个，已提交 0 步，正式记录 192/192 场。
- FACTORS　完成训练 0 个，已提交 0 步，正式记录 0/0 场。
- STUDENTS　完成训练 0 个，已提交 0 步，正式记录 192/192 场。
- E2　完成训练 12 个，已提交 36000 步，正式记录 3360/3360 场。

就绪节点 E3

在原私有工作区载入环境后执行 bash "$SV/scripts/run.sh" resume。每个训练头由已提交的双路断点恢复，已记分的回合不重跑。设备时数按任务占用时段计，多进程共享卡时会重叠。
