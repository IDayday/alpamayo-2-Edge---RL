# 成功示范的教学价值能否在训练前预测

## 研究结论

同一起点可以有多条让教师成功的路径。这里检验在相同学生、场景抽样、训练成本和保留池下，更换一组完整示范是否改变学生最终的自主驾驶表现。干预单位是训练分配，终点为独立重置的原生闭环。

**最清楚的结果是训练机会有价值。** 保留预定置换组的监督，FM 和最近示范两种分配均稳定领先把同一预算回填到其余场景的方案。进一步把最近示范换成 FM 首选，没有得到同样强度的证据。需要分开回答“要不要教这些场景”和“这些场景该教哪条示范”。

**没有估计器取得正式应用资格。** 因此本轮没有进行价值引导的教师查询回放、应用训练或外域测试。没有结果支持以新算法全面取代简单规则。

**[S1](S1/REPORT.md)　advance**　可区分分配，真实闭环价值待干预。

**[S2](S2/REPORT.md)　inconclusive**　未建立主估计器同时优于匹配随机和最近示范的证据。

**[S3](S3/REPORT.md)　inconclusive**　未形成可分辨的中心化主检验。保持效应不可区分。

**[S4](S4/REPORT.md)　negative**　未建立两位学生均从各自分配获益的证据。

**[S5](S5/REPORT.md)　unavailable**　该假设未决。 information 偶数决策同向比例 50.0%，平均差 0.02084。未同时达到 2/3 及均差为正，不换机制。

**[S6](S6/REPORT.md)　skip**　未获得足以评价该阶段主张的干预证据。没有读取正式外域标签或用开发集代替外评。 S3 没有满足全部应用资格的 W。按方案关闭生成回放和外评。

## 从成功示范到可检验的选择

RC102 的 280 场首评有 221 场原成功、59 场原失败，采用严格条件则为 218 与 62。原失败中 46 场有 562 条教师候选。13 场没有合格示范的原失败保留在全部主比较内。主开发库按 43 条来源记录分五折，估分时排除目标折的校准反馈和参考几何。无法消除父头与既往研究见过这些道路的事实。

父头 A 的 64 个校准场景各用三个动作随机偏移。其中 17 场、16 条来源记录满足回报有差且行为梯度非零。主基线为 FM，简单参照为 FM，额外参照为 不可用。

| 估计器 | 可评分场 | 两半一致率 | 实际替换 | 来源组 | 基线门槛 |
|---|---:|---:|---:|---:|---|
| N | 46 | 100.0% | 0 | 0 | 未过 |
| SHORT | 46 | 100.0% | 12 | 10 | 通过 |
| CTRL | 46 | 100.0% | 9 | 7 | 通过 |
| FM | 24 | 95.2% | 12 | 10 | 通过 |
| PAD | 46 | 19.5% | 12 | 10 | 未过 |
| CUPID | 0 | 不可得 | 0 | 0 | 未过 |
| PAD_P | 46 | 22.0% | 12 | 12 | 未过 |
| CUPID_P | 19 | 29.4% | 12 | 10 | 未过 |
| CENTER | 46 | 19.5% | 12 | 11 | 未过 |
| GUARD | 46 | 80.5% | 5 | 5 | 未过 |

[校准回合](S1/calibration/episodes.csv) · [逐分支分数](S1/estimation/scores.csv) · [选取重合](S1/estimation/overlap.csv) · [估计成本](S1/estimation/cost.csv)

PAD 使用记录车辆的独立参考与 NavSafe 回报，属于任务适配。CUPID 理论似然不可得，速度场平方范数属于代理。FM 做场内选择，区别于原工作的异常项过滤。行为投影是对真实可训练参数梯度的近似。分数只表示方向和排序，无法给单条示范标注有校准误差界的 DS 增益。

PAD 与 CUPID_P 均未进入独立训练臂，当前研究无法判定它们的原始算法与 FM 谁更有效。各方法的覆盖范围及分半方式也不同。FM 在同一候选菜单上划分噪声，PAD 和 CUPID_P 划分的是校准道路与参考梯度。详见[原始方法与本轮适配的差别](S1/ADAPTATION.md)。

**PAD 的补充描述**　分半反馈方向的余弦中位数为 0.567，经各自二阶矩调整后为 -0.001。同场候选两两次序的平均一致率为 56.0%。

**CUPID_P 的补充描述**　分半反馈方向的余弦中位数为 0.962，经各自二阶矩调整后为 0.107。同场候选两两次序的平均一致率为 58.0%。

以上补充分析只读冻结分数和投影，不能区分参考几何、回报定义与校准样本的各自作用，也不进入研究判据。

## 整组替换是否值得

BASE 与 SIMPLE 在本轮指向同一份 FM 分配。N 为每场最近示范，MIX 在每次修复槽内均匀抽取同场分支，AMOUNT 将置换组的修复机会回填到其他场景。一次物理训练使用两个同步进程完成 3,000 次全局更新。每个顺序和分配组合共享同一评测批次内的场景。别名重复的比较不再单列。

差值均为左臂减右臂。L 要求两个顺序分别为正、均值至少 1.0、按来源组重采样 20,000 次的 95% 区间下界和逐组删除后的最小值均为正，同时严格成功不减、责任接触不增。D 保留两顺序方向和安全条件。区间衡量道路构成的敏感性，不能涵盖训练随机性。

| 同批配对 | 各顺序 ΔDS | 平均 | 来源组区间 | 删除范围 | Δ成功 | Δ严格 | Δ责任 | Δ修复 | Δ丢失 | 门槛 |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---|
| BASE − 随机均值 | +0.165、+0.615 | +0.390 | -0.736、+1.644 | -0.055、+0.563 | -0.50 | -1.50 | +0.50 | -0.25 | +0.25 | 未过 |
| BASE − RAND1 | +0.375、+0.699 | +0.537 | -0.971、+2.208 | +0.051、+0.746 | +0.00 | -1.00 | +1.50 | -0.50 | -0.50 | 未过 |
| BASE − RAND2 | -0.044、+0.531 | +0.244 | -0.952、+1.425 | -0.161、+0.565 | -1.00 | -2.00 | -0.50 | +0.00 | +1.00 | 未过 |
| BASE − N | +0.650、-0.076 | +0.287 | -1.124、+1.645 | -0.127、+0.565 | +0.50 | -0.50 | +3.50 | -1.00 | -1.50 | 未过 |
| BASE − AMOUNT | +2.639、+1.488 | +2.063 | +0.177、+4.022 | +1.552、+2.393 | +7.00 | +4.00 | -3.00 | +4.50 | -2.50 | L |
| N − AMOUNT | +1.989、+1.564 | +1.776 | +0.369、+3.324 | +1.452、+2.092 | +6.50 | +4.50 | -6.50 | +5.50 | -1.00 | L |
| BASE − MIX | +0.911、+0.853 | +0.882 | -1.025、+2.961 | +0.280、+1.268 | +2.00 | +1.00 | +1.00 | +2.50 | +0.50 | 未过 |

**BASE − 随机均值**　原失败组与原成功组分别贡献 +0.084、+0.306 个全场 DS 点。每个顺序平均修复数差为 -0.25，丢失数差为 +0.25，相减得到净成功差 -0.5。未满足同时改善修复和保持的判据。

**BASE − N**　原失败组与原成功组分别贡献 -0.295、+0.582 个全场 DS 点。每个顺序平均修复数差为 -1.00，丢失数差为 -1.50，相减得到净成功差 +0.5。未满足同时改善修复和保持的判据。

**BASE − AMOUNT**　原失败组与原成功组分别贡献 +1.228、+0.835 个全场 DS 点。每个顺序平均修复数差为 +4.50，丢失数差为 -2.50，相减得到净成功差 +7.0。满足同时改善修复和保持的判据。

**N − AMOUNT**　原失败组与原成功组分别贡献 +1.523、+0.253 个全场 DS 点。每个顺序平均修复数差为 +5.50，丢失数差为 -1.00，相减得到净成功差 +6.5。未满足同时改善修复和保持的判据。

未建立主估计器同时优于匹配随机和最近示范的证据。

匹配随机限制在同场相近干预时刻、长度及初始距离的候选中。回填比较修复机会给这一组还是其他场景。MIX 每次在同场抽完整分支，用来检验多解监督。三种对照回答不同问题。

### S2 的事前预测与实测次序

| 估计器 | 可比较的非平局方向 | 整体同向 | 有方向的场内比较 | 场内同向 |
|---|---:|---:|---:|---:|
| N | 10 | 7 | 225 | 70 |
| SHORT | 9 | 7 | 182 | 47 |
| CTRL | 10 | 8 | 225 | 70 |
| FM | 6 | 5 | 61 | 18 |
| PAD | 10 | 3 | 226 | 70 |
| PAD_P | 10 | 4 | 226 | 71 |
| CENTER | 10 | 8 | 226 | 69 |
| GUARD | 10 | 8 | 226 | 69 |

同一估计器内，先把相对 N 的分差除以该场分数标准差，再对场景等权汇总。MIX 取均匀期望，回填臂单列。这里的比较共享训练头和道路，命中次数只描述一致性。场内差也包含其他替换的影响。

[逐组预期和实测差](S2/analysis/prediction_pairs.csv) · [同批选择损失](S2/analysis/selection_loss.csv)。选择损失的参照为事后最高实测均分，存在乐观偏差。

## 方法增量与外评资格

未形成可分辨的中心化主检验。保持效应不可区分。

| 同批配对 | 各顺序 ΔDS | 平均 | 来源组区间 | 删除范围 | Δ成功 | Δ严格 | Δ责任 | Δ修复 | Δ丢失 | 门槛 |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---|
| BASE − N | +1.357、+0.695 | +1.026 | -0.253、+2.324 | +0.615、+1.272 | +2.00 | +0.50 | +1.50 | +1.00 | -1.00 | 未过 |
| BASE − MIX | +1.188、+0.097 | +0.642 | -1.167、+2.586 | +0.195、+1.017 | -0.50 | -1.00 | +2.50 | +1.50 | +2.00 | 未过 |
| GUARD − BASE | -0.532、-0.097 | -0.314 | -1.684、+1.006 | -0.560、-0.002 | +2.50 | +3.00 | -1.00 | +2.00 | -0.50 | 未过 |
| GUARD − N | +0.825、+0.598 | +0.712 | -0.118、+1.521 | +0.443、+0.910 | +4.50 | +3.50 | +0.50 | +3.00 | -1.50 | 未过 |
| GUARD − MIX | +0.656、+0.000 | +0.328 | -1.085、+1.860 | -0.032、+0.689 | +2.00 | +2.00 | +1.50 | +3.50 | +1.50 | 未过 |

**BASE − N**　原失败组与原成功组分别贡献 +0.200、+0.826 个全场 DS 点。每个顺序平均修复数差为 +1.00，丢失数差为 -1.00，相减得到净成功差 +2.0。未满足同时改善修复和保持的判据。

**BASE − MIX**　原失败组与原成功组分别贡献 +0.693、-0.051 个全场 DS 点。每个顺序平均修复数差为 +1.50，丢失数差为 +2.00，相减得到净成功差 -0.5。未满足同时改善修复和保持的判据。

**GUARD − N**　原失败组与原成功组分别贡献 +0.256、+0.456 个全场 DS 点。每个顺序平均修复数差为 +3.00，丢失数差为 -1.50，相减得到净成功差 +4.5。未满足同时改善修复和保持的判据。

交叉和机制沿用诊断基线 FM。外评保持封闭。

| 进入检查的分配 | 未通过的必要条件 |
|---|---|
| GUARD | N_L、MIX_D、guard_if_required、SIMPLE_noninferior_observed、BASE_noninferior_observed |
| BASE | N_L、MIX_D |

CENTER 用同场回报波动减少道路难度混杂，PAD_P 在同样的梯度和几何上做全局中心化。GUARD 只约束预测的局部响应。稳定的分配与正向的配对效果需要独立判断。即使通过开发门，仍不能据此声称超过论文原方法或具备未见道路的迁移优势。

### S3 的事前预测与实测次序

| 估计器 | 可比较的非平局方向 | 整体同向 | 有方向的场内比较 | 场内同向 |
|---|---:|---:|---:|---:|
| N | 6 | 2 | 154 | 45 |
| SHORT | 6 | 2 | 140 | 45 |
| CTRL | 6 | 3 | 154 | 46 |
| FM | 1 | 1 | 12 | 2 |
| PAD | 6 | 2 | 154 | 46 |
| PAD_P | 6 | 2 | 154 | 50 |
| CENTER | 6 | 3 | 154 | 49 |
| GUARD | 6 | 3 | 154 | 49 |

同一估计器内，先把相对 N 的分差除以该场分数标准差，再对场景等权汇总。MIX 取均匀期望，回填臂单列。这里的比较共享训练头和道路，命中次数只描述一致性。场内差也包含其他替换的影响。

[逐组预期和实测差](S3/analysis/prediction_pairs.csv) · [同批选择损失](S3/analysis/selection_loss.csv)。选择损失的参照为事后最高实测均分，存在乐观偏差。

GUARD 沿用 CENTER 的原始评分，在已确定的场景上额外做保留几何筛选。上表按原分计，不能将两行当作独立的排序证据。低于 50% 分半门槛的方法仅作探索性记录。

六个同权重端点在 S2 和 S3 两批形成 1,680 个对应回合，其中 36 个成功状态变化。仅把复用头换回旧批记录会改变 MIX 与 N 的排序。两个批次提供对评测波动的观察，不能作为新的训练顺序计数。详见[同权重比较](S3/analysis/repeated_head_orders.csv)和[替换敏感性](S3/analysis/substitution.csv)。

## 学生特异性与学不会的可能机制

A 为 RC102，B 为历史 joint。两者用同一教学菜单和保留输入，各自重算父动作、去噪输入和反馈。历史 joint 见过该库，交叉只涉及同架构的两个能力阶段。

冻结规则在两位学生间改变 10 场选择，覆盖 7 条来源记录。交互项为两名学生各自方案相对对方方案之差的平均。

其中 7 场来自两端都缺少完整 FM 标签而分别回退到自己的最近示范，3 场来自两个可打分菜单的置换差异。干预针对含回退的完整规则，不能把全部差异归因于 FM 排序。见[分配来源](S4/DESIGN_NOTES.md)。

| 同批配对 | 各顺序 ΔDS | 平均 | 来源组区间 | 删除范围 | Δ成功 | Δ严格 | Δ责任 | Δ修复 | Δ丢失 | 门槛 |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---|
| AA − AB | -0.714、-0.688 | -0.701 | -2.311、+0.830 | -1.044、-0.375 | -3.50 | -5.50 | +0.50 | -1.00 | +2.50 | 未过 |
| BB − BA | -0.673、+0.163 | -0.255 | -1.945、+1.310 | -0.650、+0.139 | +1.00 | +1.50 | +2.50 | +0.50 | -0.50 | 未过 |
| interaction | -0.694、-0.262 | -0.478 | -1.511、+0.505 | -0.778、-0.228 | -1.25 | -2.00 | +1.50 | -0.25 | +1.00 | 未过 |
| AA − NA | -0.050、-0.312 | -0.181 | -1.200、+0.802 | -0.393、+0.110 | +0.00 | -0.50 | +2.00 | +0.50 | +0.50 | 未过 |
| BB − NB | +0.879、+0.052 | +0.465 | -1.060、+1.992 | +0.028、+0.729 | +2.50 | +1.50 | +2.00 | +1.50 | -1.00 | 未过 |

未建立两位学生均从各自分配获益的证据。

在相同场景、相同介入时刻及相近教师 DS、修复长度与初始距离下，选取 12 对示范检验预测控制时对同步特权输入的依赖。用奇数决策配对，偶数决策同向比例 50.0%，平均方向差 +0.02084。

该假设未决。

成功描述教师在其输入和控制条件下能完成场景。学生还需要从部署输入恢复决策，并在自主驾驶中把学到的动作转化为进度和安全。机制测量只能支持已配对的特定干预，不能分离所有共同变化，也不能从一次失败反推出唯一原因。

## 生成、迁移与独立确认

训练侧生成回放　无达到开发门槛的 W，禁止打开确认集

未获得足以评价该阶段主张的干预证据。没有读取正式外域标签或用开发集代替外评。

没有满足来源隔离的新鲜同域确认集。历史 WorldEngine 面板最多提供外域复核。未做域间指标换算，也未换测试域再试。

S3 判定后收到的 [TRACE300 研发面板](external/trace300/README.md)已按来源排除 D 和原外评道路，选出 48 条记录的 150 场。其中 89 场曾用于 SJC55/110 训练。本研究没有在该面板上运行模型或读取终点。它没有替换 S1 冻结的历史 WorldEngine 104 场。

## 论文可以支持的主张与后续问题

本研究把成功教师的选择、修复机会的分配、旧能力保持、估计器误差和学生身份分开检验。固定采样预算与终点，用成组反事实直接连接训练前排序和训练后的闭环表现。可主张的范围限于各阶段通过的预定检验。多个方法共用同一开发库，筛查所得的最好均值不能代替独立确认。

后续值得解决的问题包括如何取得由训练来源完全隔离的新鲜道路，如何用更多独立训练顺序分离训练方差，以及怎样设计可单独操纵信息可见性且不改变教师动作的干预。本轮未追加这些实验。

## 预算、复用与恢复

共完成 22 个新训练头，66,000 次提交更新。两个校准节点共 384 回合，开发面板新增 8,960 回合，外域 0 回合。逐设备合并并发时段后为 362.69 GPU 小时，包含启动和技术恢复。负载按派发与十分钟巡检的离散快照记录，无法据此证明连续利用率。

复用原 A 示范和保留池、RC102 及历史 joint、冻结编码与 KV、原生控制器和评测接口。新学生各自初始化优化器。相同训练输入和顺序只训练一次。校准梯度故障从私有历史恢复，已评分回合不重试。

[学生与预算](TRAINING.md) · [预算](budget.csv) · [任务用量](resources.csv) · [设备时数](device_time.json) · [技术恢复](S1/recovery.md) · [台账](ledger.json) · [接续入口](progress.md)

- S2　[frozen/design.json](S2/frozen/design.json) · [frozen/aliases.csv](S2/frozen/aliases.csv) · [training/checkpoints.csv](S2/training/checkpoints.csv) · [native/episodes.csv](S2/native/episodes.csv) · [analysis/contrasts.json](S2/analysis/contrasts.json) · [analysis/paired_strata.csv](S2/analysis/paired_strata.csv) · [decision.json](S2/decision.json)
- S3　[frozen/design.json](S3/frozen/design.json) · [frozen/aliases.csv](S3/frozen/aliases.csv) · [training/checkpoints.csv](S3/training/checkpoints.csv) · [native/episodes.csv](S3/native/episodes.csv) · [analysis/contrasts.json](S3/analysis/contrasts.json) · [analysis/paired_strata.csv](S3/analysis/paired_strata.csv) · [decision.json](S3/decision.json)
- S4　[frozen/design.json](S4/frozen/design.json) · [frozen/aliases.csv](S4/frozen/aliases.csv) · [training/checkpoints.csv](S4/training/checkpoints.csv) · [native/episodes.csv](S4/native/episodes.csv) · [analysis/contrasts.json](S4/analysis/contrasts.json) · [analysis/paired_strata.csv](S4/analysis/paired_strata.csv) · [decision.json](S4/decision.json)
- S5　[decision.json](S5/decision.json)
- S6　[decision.json](S6/decision.json)

## 冻结、实测与判读的提交

- [BANK](https://github.com/IDayday/alpamayo-2-Edge---RL/commit/355eb087102007db434858830c0ae37e8830e03f)　done　固定 RC102、原 joint、A 库与初始分组。
- [ENGINE](https://github.com/IDayday/alpamayo-2-Edge---RL/commit/95b39ad92d8fd6bc28e8e3b48addfddf1fd3fb0c)　done　适配 A 配方、配对分析、单策略原生评测、租约和双路恢复。
- [SPLIT](https://github.com/IDayday/alpamayo-2-Edge---RL/commit/0b0e33a3a830db67e599e98bbe8e27a223e07ac0)　done　D 按 drive 交叉校准。WorldEngine 只作历史外域复核。
- [PROBE](https://github.com/IDayday/alpamayo-2-Edge---RL/commit/1371a30f7ce6872ab9a59785b8aea163b36e2ad0)　done　A 完成校准、行为梯度和固定菜单计算。
- [SCORES](https://github.com/IDayday/alpamayo-2-Edge---RL/commit/fda5b174b9530ae643e9cf5b1e2b1f10d5063446)　done　已按折冻结分数、稳定性和匹配随机流。
- [S1](https://github.com/IDayday/alpamayo-2-Edge---RL/commit/f2448465e70706a8ba1e5435abffc678fa9376fc)　advance　主基线 FM 达到预设可辨识门槛。
- [L2](https://github.com/IDayday/alpamayo-2-Edge---RL/commit/4dce2bdb3254d11f1936c93fb0e3f1dda756dcc7)　done　L2 已冻结配方、方向、别名和分块评测。
- [FACTORS](https://github.com/IDayday/alpamayo-2-Edge---RL/commit/299c7dacb1659b316a8cc75c607e90776d4155bd)　done　按优先级确定 information，共 12 个配对。
- [STUDENTS](https://github.com/IDayday/alpamayo-2-Edge---RL/commit/e18fd161a53d5028ff16019653f47b95a3ccf823)　done　B 完成校准、行为梯度和固定菜单计算。
- [E2](https://github.com/IDayday/alpamayo-2-Edge---RL/commit/bb92df7451126d685a88f4c5ed8ab082da41c0d1)　done　已归档训练、原生面板和配对估计。
- [S2](https://github.com/IDayday/alpamayo-2-Edge---RL/commit/491e4ba3c8417e8b0e2d3871ad2944b75cb737bc)　inconclusive　未建立主估计器同时优于匹配随机和最近示范的证据。 沿用 S1 预定修正进入 L3，不追加搜索。
- [L3](https://github.com/IDayday/alpamayo-2-Edge---RL/commit/4053f03d5c7fb9fd25b5e289b5cde7cf626a515a)　done　L3 已冻结配方、方向、别名和分块评测。
- [E3](https://github.com/IDayday/alpamayo-2-Edge---RL/commit/75f4f1788da330de029d03e773127f80b0053be2)　done　已归档训练、原生面板和配对估计。
- [S3](https://github.com/IDayday/alpamayo-2-Edge---RL/commit/e3350e69a7db4246fbe21f9dd2c9a3d492d2a226)　inconclusive　未形成可分辨的中心化主检验。保持效应不可区分。 交叉和机制沿用诊断基线 FM。外评保持封闭。
- [L4](https://github.com/IDayday/alpamayo-2-Edge---RL/commit/50c0f7c410b49389f335a7a04cf6dd5ee53e8fc4)　done　已冻结两名学生及同一菜单的完整双向交叉。
- [L5](https://github.com/IDayday/alpamayo-2-Edge---RL/commit/33f6129b52e3762fce50f4c14df67dba86b99b71)　unavailable　information 偶数决策同向比例 50.0%，平均差 0.02084。未同时达到 2/3 及均差为正，不换机制。
- [GUIDE](https://github.com/IDayday/alpamayo-2-Edge---RL/commit/43f87255449a74940dccba7b4e2c717c451cf10d)　skip　无达到开发门槛的 W，禁止打开确认集
- [E5](https://github.com/IDayday/alpamayo-2-Edge---RL/commit/b62a6b8fd31d080ae5e51f154d77939e16614cd0)　skip　必要输入不可用
- [S5](https://github.com/IDayday/alpamayo-2-Edge---RL/commit/8bfa55f2e917fd16834dc989cf2cc0a06940b334)　skip　必要输入不可用
- [E4](https://github.com/IDayday/alpamayo-2-Edge---RL/commit/9936ac5503ea2e1a91bccf5f2d5ed00a1e127d9f)　done　已归档训练、原生面板和配对估计。
- [S4](https://github.com/IDayday/alpamayo-2-Edge---RL/commit/1baa6582c6c543c59abd32fbfc3ac1f3811e9ba2)　negative　未建立两位学生均从各自分配获益的证据。 保留 S3 冻结决定，等待并行节点汇合。
- [L6](https://github.com/IDayday/alpamayo-2-Edge---RL/commit/c655a3ef95d646b677321591d6b174f378950774)　skip　无达到开发门槛的 W，禁止打开确认集
- [E6](https://github.com/IDayday/alpamayo-2-Edge---RL/commit/84ebef7b59a9b8924c5f907b3588ef0eda8c9e9c)　skip　必要输入不可用
- [TEST](https://github.com/IDayday/alpamayo-2-Edge---RL/commit/5c57bf7fa793b2d5504e982bd92541074146f171)　skip　必要输入不可用
- [S6](https://github.com/IDayday/alpamayo-2-Edge---RL/commit/5f6194cbf2ac0111b9dda7b5a4baf895c2a22541)　skip　必要输入不可用
