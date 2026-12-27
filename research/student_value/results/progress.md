# Student Value 研究进度

2026-12-27 02:47:15 UTC

- BANK · done　固定 RC102、原 joint、A 库与初始分组。
- ENGINE · done　适配 A 配方、配对分析、单策略原生评测、租约和双路恢复。
- SPLIT · done　D 按 drive 交叉校准。WorldEngine 只作历史外域复核。

就绪节点 PROBE

在原私有工作区载入环境后执行 bash "$SV/scripts/run.sh" resume。每个训练头由已提交的双路断点恢复，已记分的回合不重跑。设备时数按任务占用时段计，多进程共享卡时会重叠。
