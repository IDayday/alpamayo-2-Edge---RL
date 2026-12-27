# 研究起点与前人工作

本页是开发依据。后续所有判据在 [PROTOCOL.md](PROTOCOL.md) 单独规定。旧方案及结果保持原样。

## 已有结果可以节省什么

| 证据 | 可用结论与限制 | 本轮决定 |
| --- | --- | --- |
| [A 的预定目标](../full_selection/PROTOCOL.md) · [实际分配](../full_selection/results/plan/assignments.csv) · [4,480 回合](../full_selection/results/native/episodes.csv) | J 对随机均值 +1.693 DS，平均多修复 6.25 场，平均丢失不变。J 对 L +1.140，过线。J 对 N +0.808，区间 [−0.676, 2.434]，未过。交互 −0.003 | 不重做四格分割。N 必留，价值分为修复、保持与责任风险 |
| [训练前预测](../full_selection/results/predictions.csv) · [固定历史前向](../full_selection/results/fixed/) | 四个新分配上，距离 6/6，独立和共享拟合各 5/6，三者都选 X。R1 固定输入跟踪好于 R2，DS 低 1.063 | 同时报告实选方案与相对损失。分配等同不重复训。固定输入只能作诊断 |
| [A 菜单](../full_selection/results/plan/menus.csv) | 46 场 562 条，七个完整分配覆盖 130 条不同分支。以方案为行、场景内分支为列，0/1 入选矩阵减去 N 后秩为 5。L+J=X+Y | 4,480 回合不能当成 4,480 个独立的估值标签。先验证成组选择，禁止据此声称每条分支都有真实价值标签 |
| [C41 判据](../selection_scope/PROTOCOL.md) · [840 回合](../selection_scope/results/native/episodes.csv) · [历史接触](../selection_scope/results/historical/contacts.csv) | B 限一维、P 只换程序、J 全开放。新 41 依次 90.527、89.538、90.043。B−J +0.483 [−1.385, 2.416]。与 40 等权 +0.905 [−0.380, 2.342]。两顺序平均少丢 3 场，修复数相同。B 同头两评都成功 242 场，成败变动 12 场 | 主比较未过，冻结候选范围扫描。A、C 不合并作独立重复。禁止按最终成败简单给单条示范贴标签 |
| [历史汇总](../full_selection/README.md) · [P27–28](../compatibility/p27_28/results/) | 局部干预没有形成稳定的全库预测。原 A 中 14 个完整终点都未修复的 29 个父失败里，20 个已有合格示范 | 仅作动机，不从这 29 个失败挑个案。研究“是否值得教”和“值得教哪条” |

全部 280 场、43 条记录都参与了开发。新训练分配可以构成前瞻的开发检验，不能使历史道路变成盲测集。所有实际分析要注明证据层级。

## 优先复用的研究基础

| 原始入口 | 要继承的部分 | 对本项目的改写 |
| --- | --- | --- |
| [PAD](https://arxiv.org/abs/2611.25604) · [项目](https://perfectxu88.github.io/PAD/) | 驾驶结果校准、投影梯度、局部几何、删除重训 | 从按库选子集改为同场成功修复的相对替换，保留原校准方向作对照 |
| [CUPID](https://arxiv.org/html/2506.19121v2) §5、§7.2、附录 A.1 | 以学生闭环回报衡量示范影响，实测选取效果 | 区分理论似然、扩散代理和跟踪误差。S1 只有实际可算的版本才允许标注 |
| [DataMIL](https://arxiv.org/html/2505.09603v1) 图 2 | 单独验证估计器与目标的适用性 | 比较代理排序和重训后决策损失 |
| [Agentic-Teacher](https://arxiv.org/abs/2611.17394) · [CuraEval](https://arxiv.org/abs/2610.38221) | 冻结策略损失过滤，长度和评测协议的混杂 | FM、长度、随机、等预算混合及固定终点 |
| [FOCUS](https://arxiv.org/abs/2612.29411) · [Agentic Data Curation](https://arxiv.org/abs/2612.06252) · [CritiqueWheel](https://arxiv.org/abs/2612.02720) | 观察约束、策略一致性与示范可转化性 | 成组干预验证一个机制，低估值本身不作原因 |
| [TUCO](https://arxiv.org/abs/2610.05407) · [训练归因误差](https://arxiv.org/abs/2605.18814) | 多回合影响向量、实际优化器与近似误差 | 分开预测修复与保持，记录近似的使用范围 |

复用思想与代码时注明具体来源、版本和差异。凡没有原方法所需输入的实验须改名为适配或代理。研究贡献由实测对照决定。
