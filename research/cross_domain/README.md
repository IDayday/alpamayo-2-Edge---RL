# Alpamayo 2 Edge 双域训练记录

**2026-12-24 阶段快照** · [配置 JSON](settings.json) · [双域总览](CrossDomain90.html) · [短训选型](Selection90.html) · [原始对照数据](baselines.json)

NavSafe 上的 `u_either` 在同集训练与评测中达到 **90.94 DS，成功 242/280**。HUGSIM 和 WorldEngine 实验都从原始 Edge 独立起训，使用这套示范选择与控制监督方法。两域均未加载 NavSafe 训练权重。WorldEngine 继续训练，HUGSIM 在第二轮后暂停。第三轮未完成的采集未计入成绩。**本轮独立测试成绩待测**。所有分数按 0 至 100 显示。

## 已经测到什么

| 数据集 | 已核验的训练步数 | 最近一次完整的过程评测 | 该分数的含义 |
| --- | ---: | --- | --- |
| HUGSIM | 14,500 / 40,000 | 6,000 步，HDS **57.33** | 216 个训练场景，与首次采集 52.10 对比。14,500 步的整批结果未齐 |
| WorldEngine | 28,200 / 80,000 | 24,500 步，EPDMS 下界 **74.89** | 第 7 批 243 场，更新该批之前测量。同批 R-CSD 75.46，旧迁移版 70.42 |

HUGSIM 的普通成功数从 106 增至 120，新增 28 场，失去 14 场。碰撞从 101 降到 81 场。另按“成功且 HDS 至少 80”统计，新增 28 场，失去 18 场。初次采集与原始模型独立复测的分数分别为 52.10 和 52.03，均采用航向修正。iLQR 的 50 毫秒求解时限会造成运行波动。

WorldEngine 的第 2 至第 7 批覆盖 1,455 个不同场景。每批使用不同的训练断点，汇总均分差为 **−1.31**，按 102 份来源日志分组重采样的 95% 区间为 [−3.18, +0.55]。本轮有 826 场高于 R-CSD，606 场更低，23 场持平。落后超过 50 分的 166 场里，120 场的可行驶区域合规率较低。该统计反映训练中的现象，无法归因于单项设计。历史 R-CSD 在训练采集时从 8 条中随机取 1 条，本轮直接生成 1 条。终点评测均为单轨迹自主驾驶。

| 历史评测，训练完成后 | 场次 | 原始 Edge | 基础 R-CSD | 旧迁移版 B |
| --- | ---: | ---: | ---: | ---: |
| HUGSIM 主测试 | 107 | 52.80 | 58.40 | 61.54 |
| KITTI-360 迁移 | 113 | 32.78 | 37.17 | 14.56 |
| HUGSIM 未见合计 | 220 | 42.52 | 47.50 | 37.41 |
| HUGSIM 全量，含训练 | 436 | 47.23 | 52.77 | 49.36 |
| WorldEngine 独立测试 | 104 | 37.42 | 83.75 | 73.61 |

旧迁移版 B 曾把一条修正的监督压缩到最多六帧，使用位置主损失。表中 R-CSD 和 B 分别完成 HUGSIM 40,000 步与 WorldEngine 80,000 步。KITTI-360 的 113 场来自同一来源组，不提供跨来源置信区间。

## 五项设置与短训筛选

每组从原始模型训练 1,000 步。HUGSIM 共 15 组，WorldEngine 共 18 组，每域各有两组拆解对照不参与排名。只根据训练场景选型，先按总分，再按合规率、接触场次与原始配置优先级打破平局。

| 选择项 | HUGSIM · `x_hcombined` | WorldEngine · `x_w4s` |
| --- | --- | --- |
| 参考速度 | 首个 0.5 秒的位移模长除以 0.5，广播到五次控制 | 前五个 0.1 秒区间分别求速 |
| 控制监督权重 | 转向 65%、速度 15%、加速度 20% | 同左 |
| 修正目标 | 从专家规划推导跟踪命令 | 同左 |
| 几何与控制 | 预测和标签都采用沿路径投影 | 双侧投影，使用整数时钟 |
| 专家程序 | 原 22 种、地面和交通约束 6 种、World4Scorer | 原 10 种和 World4Scorer 的两种分支 |
| 短训未适配 → 首位 | 52.42 → **58.17**，216 场 | 48.43 → **57.74**，150 场 |
| 第一名相对第二名 | +2.44，95% 区间 [−0.42, +5.15] | +0.40，95% 区间 [−2.07, +2.83] |

两域前两名的配对区间都跨零，当前选择不代表唯一最优。WorldEngine 的 DriveRL 增补组为 56.24，DriveRL 与 World4Scorer 合并组为 57.34。[HUGSIM 短训表](experts/HUGSIM/all_pilots.csv) · [WorldEngine 短训表](experts/WorldEngine/all_pilots.csv) · [专家清单](experts/expert_registry.json)

## 正式训练设置

首轮复用短训阶段已生成的候选库，HUGSIM 库有 31 种程序，WorldEngine 库有 21 种。选轨前分别过滤至 29 和 12 种，后续轮次只搜索入选程序。配置中的 `relative_schedule_in_decision_steps` 按 `[相对介入时刻的决策步数, 专家代号]` 记录接力顺序。HUGSIM 一步 0.25 秒，WorldEngine 一步 0.5 秒。例如 WorldEngine 的 `LC` 在第 5 步由 L 交给 C，即介入后 2.5 秒。`W4J` 是 World4Scorer 的平滑分支。

1. 在每轮训练清单上由学生独立采集，保留达标行为。对需修正的场景，考察起点与距离轨迹结束约 6、3.5、1.8 秒的入口，按仿真步长取整并去重。两域不同的合格阈值见配置中的 `domains.*.protocol`。
2. 先计算每个场景的局部参考示范。跨场景优化时，`axisEither` 允许换介入时刻或换专家程序。候选必须与参考共享介入时刻或相对接力计划，允许两者都相同。按整条成功分支选轨，在多个时间偏移及专家切换邻域采样控制监督，保留介入前一帧。每步抽 10 个修正或前缀样本、6 个成功回放样本。
3. 冻结 VLM，训练动作专家最后五层、最终归一化和动作输出投影，共 35,396,098 个参数。8 卡，每卡 2 个样本。每次更新使用 4 个去噪探测步，损失以控制跟踪为主，分轮校准修正梯度的加权 95 分位上限。成功回放与前缀以该轮父策略为保留目标。
4. AdamW 峰值学习率 8e−6，梯度范数上限 1。每轮预热 80 步，末段 30% 余弦衰减到峰值的 20%。首轮种子 1222240，逐轮加一。两域首轮均为 6,000 步。HUGSIM 随后四轮各 8,500 步，重访同一批 216 场。WorldEngine 随后二十批各 3,700 步，5,000 场固定分片互不重复。
5. 正式评测只有学生部署，单条轨迹，无外接修正头。HUGSIM 使用 [d558ea09 航向修正](https://github.com/IDayday/VLA-AD/commit/d558ea0928ddc751882aef526df268c398774625)，驾驶种子 20261122。HDS 为逐场 PDMS 与路线完成率乘积的均值。WorldEngine 每次执行前五个 0.1 秒轨迹点，每场计 13 个窗口，缺失窗口在上下界分别计 0 和 100。逐批的配对分差剔除双方共同的无效路线。

## 数据与复核

| 数据 | HUGSIM | WorldEngine |
| --- | --- | --- |
| 固定清单 | [场景与划分](formal/HUGSIM/roster.csv) | [场景与分片](formal/WorldEngine/roster.csv) |
| 正式训练 | [断点与采样](formal/HUGSIM/stages.csv) | [断点与采样](formal/WorldEngine/stages.csv) |
| 学生评测 | [过程指标](formal/HUGSIM/progress.csv) | [分批指标](formal/WorldEngine/progress.csv) |
| 监督记录 | [逐场选轨](formal/HUGSIM/scenes.csv) | [逐场选轨](formal/WorldEngine/scenes.csv) |
| 本地 HTML | [控制](control/HUGSIM_control.html) · [专家](experts/HUGSIM/HUGSIM_experts.html) · [长训](formal/HUGSIM/HUGSIM_training.html) | [控制](control/WorldEngine_control.html) · [专家](experts/WorldEngine/WorldEngine_experts.html) · [长训](formal/WorldEngine/WorldEngine_training.html) |

[NavSafe 版本对比](NavSafe_three_versions.html)与[同场 280 条记录](NavSafe_matched_280.csv)保留了方法来源。列 E、R、T、U 依次为原始 Edge、R-CSD v40、RC102 和本轮使用的方法在 NavSafe 上的历史版本。这四列的 DS 为 65.89、80.80、85.01、90.94，官方成功数为 142、203、221、242。该数据集使用同一组场景训练与评测。

克隆仓库后可在本地打开 `CrossDomain90.html`。在仓库根目录用 Python 3 和 NumPy 执行以下两条命令。第一条检查分片、训练断点、采样计数与配对分差。第二条从分组总分重算入选设置的排名与区间。

```bash
python research/cross_domain/verify.py
python research/cross_domain/selection/recompute.py
```

配置 JSON 是本轮实验记录，包括 33 组短训配方、正式训练计划和已完成轮次的实际配置。复核只需公开表格。仓库原有训练入口保持不变，复跑双域长训还需要对应的仿真资产、环境适配代码和模型权重。
