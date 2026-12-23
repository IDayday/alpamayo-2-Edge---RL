# 结果字典

[主表和选择口径](../RESULTS.md) · [代码入口](../REPRODUCE.md)

| 文件 | 内容 |
| --- | --- |
| [runs.csv](runs.csv) | 每组 280 场的 DS 均值、官方成功数、严格成功数、接触场景数、责任接触数及原文件摘要 |
| [navsafe.csv](navsafe.csv) | 同一场景在不同运行中共享匿名编号。`case` 是场景，`drive` 是原始驾驶记录组，`log` 是日志段，`fold` 只用于增量三折。`contacts` 是本场接触次数 |
| [banks.csv](banks.csv) | 三轮主库的父权重、候选去重、覆盖和决策数量。B 是反馈前的主库 |
| [assignments.csv](assignments.csv) | 逐场示范选择，按库和场景在本地编号。`time_index` 按时刻排序，`program_index` 按相对切换程序排序，`candidate` 从零开始。编号只在同一库、同一场内可比 |
| [selection.json](selection.json) | 选择代价、发生实际接力的数量、重合标签敏感性、覆盖证书摘要。组合计数用字符串保留大整数精度 |
| [parity.json](parity.json) | 便携代码对原始候选库及反馈库重算结果。`changed` 表示与内部训练记录不同的选择数 |
| [feedback.json](feedback.json) | 第二轮回退统计、反馈保留和命令梯度保护 |
| [efficiency.json](efficiency.json) | 固定渲染预算、时刻检查及单决策放松的离线查询实验。`excess_fraction` 是相对完整参考的拟合代价增幅 |
| [transfer.json](transfer.json) | 航向修正后的历史 HUGSIM 结果。分项为百分制 |

`time_cross` 表示保持 L 的程序、改用所选时刻的候选实际存在，`program_cross` 表示保留 L 时刻、改用所选程序的候选实际存在。只有两项都改变时才用这些列区分完整矩形。`mixed` 只在实际执行至少两种专家策略时取 1。

### 运行命名

- `*_hist` 是历史基线。缺少底层记录的字段留空。`root` 和 `rootR` 是同一 RC102 的两次评测。`old` 是从同一权重用旧数据续训的参照。
- `first`、`nearest`、`local`、`joint` 是第一轮的固定优先级、最近、逐场独立和联合选择。数字 2、3 区分额外训练顺序。`cv_*` 合并增量训练的三折预测，每场只进入其所在留出折一次。
- `rect` 是对 20 场开放时刻和程序的早期交叉对照，`same` 是其中 16 场首位专家一致的更严版本。两位数字表示是否开放相应轴。`case*`、`profileOne` 和 `bg*` 是探索性局部示范与背景权重对照，不能当作主方法的独立重复。`_rep` 是独立执行的标识，是否同一权重以摘要为准。
- `j_*` 是第二轮。`j_protected_rep` 复用同权重重新驾驶，`j_protected2` 和 `j_protected3` 则重新训练。`u_*` 预留给第三轮。首批快照未发布不完整的学生成绩。

严格成功为官方成功、到达目标且没有接触。`fault` 统计以责任接触为终止原因的场景。日志段、驾驶记录和场景使用不同匿名编号，未发布原始定位信息、图像、轨迹或具体日期。哈希用于核对来源，不替代完整数据集。

## 单步诊断补充

这些文件对应[单步替换分析](../MECHANISM.md)。同一场景沿用自主评测表中的匿名编号。这里没有任何学生自主驾驶全场的分数。

| 文件 | 观察单位与读法 |
| --- | --- |
| [substitutions.csv](substitutions.csv) | A 短名单和 C 完整库的 6,827 个单步检验。用库、场景、接管时刻、程序、替换时刻定位。`switch` 表示原轨迹该时刻确实换人，`nominal_goal` 为原轨迹无接触到达，`qualified` 是换入父策略一次后仍满足修正门槛，`goal` 是换入后无接触到达，`contact` 表示有接触。`remaining_ticks` 从替换决策算至结束 |
| [matched_pairs.csv](matched_pairs.csv) | 满足记录、观测和计划一致要求的 701 对比较。`matched_set` 在库内有效，空组无配对。`split_tick` 表示后续专家身份第一次不同的时刻。`prefix_equal` 汇总两条名义轨迹和两条替换轨迹的分歧前核对。`both_reached` 要求四条轨迹都真正走到这个时刻。`clean` 还检查名义 DS 为 100、无接触到达、替换结果可评分且无回退。两个条件单独记录。`different_plan_at_split` 空值表示替换后未共同到达分歧点 |
| [queries.csv](queries.csv) | 两轮短名单的 1,632 个可查询位置。每种方法的 0/1 表示是否询问。`round` 是实际自适应查询轮，空值未询问。`preview_loss` 是固定预览响应的该处残差平方，`total_loss` 是该候选含前缀的总残差。`continuation_sec` 为离线实测的该条续驶耗时，跨进程求和不等于墙钟时间 |
| [query_cost.json](query_cost.json) | 每种策略的核对摘要。`achievable` 为固定响应下逐场选择的残差之和，`refit` 为共享参数重拟合后含保留项的实际代价。`optimistic_trial` 仅为试算。A 的证书使用事后全表，C 以第四轮后乐观全集为准 |
| [student_history.csv](student_history.csv) | 第一轮 46 场、每场 3 个配对顺序。两种策略相对父模型的控制误差改善及同场入口替换后的合格率差。`paired_entry_pass_delta` 以比例为单位 |
| [retention.csv](retention.csv) | 第一轮 221 个原成功场景，三种顺序下动作偏移平方的 J 减 L，正值表示 J 偏离更大 |

`entry`、`tick` 和 `split_tick` 以 0.1 秒为一单位。程序代码见[算法说明](../ALGORITHM.md)。第三轮新增程序 `L20S50P` 表示 L 运行 20 tick、S 运行 50 tick、最后交给 P，`D20S45P` 同理。所有配对标记由仿真日志离线核验。公开摘要可复算分母、差异、暴露和查询计数，无法单独复验原始图像是否相等。

## 固定参考与共同增益

[可学习性分析](../LEARNABILITY.md)使用第一轮 A 的 46 个可修正场景。下面的表单独计量控制误差与局部模型，未增加新的自主闭环分数。

| 文件 | 定义 |
| --- | --- |
| [fixed_references.csv](fixed_references.csv) | 每行是一个场景、一个训练结果、一份参考示范。`rule` 标记实际训练规则，`reference` 标记比较对象，`order` 为每种规则的第几次训练抽样。`candidate` 与同一 A 场景的 [assignments.csv](assignments.csv) 对齐。`parent` 和 `student` 为同一参考上的加权 Huber 控制误差。两套规则在 31 场选中相同轨迹，仍保留两列对应的记录 |
| [surrogate_gains.csv](surrogate_gains.csv) | 每个 `criterion` 和场景一行。`menu_floor` 是所有候选的最低初始代价，`scale` 是单场最大可能改善，`retention_share` 是分摊代价，`gain` 是已经扣除分摊代价的净增益。归一化增益为 `gain / scale`。每一套分配的总代价为所有场景 `menu_floor - gain` 之和 |
| [learnability.json](learnability.json) | `tables` 记录原始与相对改善。按原始驾驶记录聚类重采样 20,000 次，使用多项式计数与固定种子 122328。`margins` 记录各场景固定分配后重新拟合的共同改善上下界，键为保留权重倍率，`expanded` 使用同一组对偶权重检查较大空间。负的数值上界给出冲突证据。正上界单独不能证明可行 |

简化算例与逐场统计可通过 [margins.py](../reference/margins.py) 和 [learning.py](../reference/learning.py) 复核。匿名汇总保留输入摘要，原始矩阵、仿真输入和模型文件需本地重建。
