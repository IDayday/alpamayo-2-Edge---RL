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
