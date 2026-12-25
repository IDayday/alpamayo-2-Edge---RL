# 服务器执行单 · P15a–c、P16a–b

在 `IDayday/alpamayo-2-Edge---RL` 的 main 完成实现、实际运行和脱敏结果推送。[实验定义](README.md) · [固定任务表](design/) · [槽位](slots.py) · [虚拟终点](virtual.py)

只做实现、运行、原始数据导出和提交。不要分析实验结果、统计成功率、判断方法优劣、作图、写报告或决定是否扩试。不计算或核验哈希、不校验文件、不做完整性审计、测试套件、预检、复验或校验清单。旧脚本只复用实际运行函数，不启动其整套流程。保留原有设备授权、设备租约、任务锁、STOP/PAUSE、运行错误处理和断点续跑。

## 准备

同步主分支，保留其他修改，可另用独立 worktree。沿用原容器、依赖、渲染器及私有目录，按旧作业记录定位。OLD1314 指上一轮 P13/P14 私有输出，O 指本轮独立私有输出，已有资产只读。沿用原 R、P、Y、OLD、OLD456、OLD789、OLD1012、OFF、H、NAV_ENV、WE_MODEL、EMBED_CACHE、LOCAL、FEATURES 等必要设置。

| 资产 | 来源 |
|---|---|
| RC102 | OLD/A/root.json 中 snapshot，所有新训练的初始化 |
| P14 旧头 | OLD1314/train/头名/100.pt 及原 slots.csv、50.pt、原观测；别名按 [heads](design/heads.csv) 和 [links](design/links.csv) |
| K、示范和特征 | Y/reports/root/rows.json 的原排序，Y/study/main/library.json、tune.json、Q192.pt、Y/training/local/design.json、Y/features 和现有特征缓存 |
| 运行接口 | [P13–14 脚本](../p13_14/results/scripts/)，[P12 共同拟合求解器](../p10_12/results/scripts/p12.py)，[P8 特征捕获](../p789/results/scripts/encode.py) |
| 新记录 | O/train、O/native、O/dense、O/fm4、O/P16a 等。旧代码中的 O 必须改指本轮目录 |

在仓库根执行。先将 O 设为实验盘上本轮私有输出目录。第一次复制固定输入，续跑沿用同一 O 和已有状态，不覆盖已有冻结记录。

```bash
export R="$PWD"
export PYTHONPATH="$R${PYTHONPATH:+:$PYTHONPATH}"
export PLAN="$R/research/compatibility/p15_16"
export OUT="$PLAN/results"
mkdir -p "$O/plan" "$OUT/scripts"
cp "$PLAN"/design/*.csv "$O/plan/"
```

已有输入表可直接使用；若需要程序生成，用 `python3 -m research.compatibility.p15_16.plan "$O/plan"` 替代复制。实现 `results/scripts/run.sh`，含 p15a、p15b、p15c、p16a、p16b、export、all。实现后运行 `bash "$OUT/scripts/run.sh" all`，实际监控到所有可执行作业结束。不得只排队就交付。

## 调度

1. [train.csv](design/train.csv) 是唯一训练队列。P15a 14 头，P15b 2 头，P15c 4 头，P16b 8 头。每头恰 100 步，共 2,800 步。P14 旧头直接引用，virtual 无训练。不要新建未列的训练、评分规则或候选，不启动 P12b。
2. [episodes.csv](design/episodes.csv) 是唯一仿真队列。194 条真实学生 full、32 条 virtual。P15a 28、P15b 24、P15c 16、P16a 32、P16b 126。按 stage 隔离处理。每个 block 同一 worker/lane，position 顺序串行，块间并行，尽量在同一设备组完成同场对照。独立重置、独立推理历史。各阶段不受得分影响。
3. P15 各项与 P16a 可以并行。**P16a 所有预定预测输出先落盘，之后才开始 P16b 的新训练和 full**。记录原始时间、参考行、虚拟回合和技术状态，可阶段性推送。技术上无法运行的项在预测阶段记 unavailable 和具体原因，其他预测继续。完成可执行部分后保持这些缺失标志，继续 P16b 固定队列，不能事后补预测、改系数或换组合。
4. 复用相同缓存和已完成状态，未完成项可按原 RNG 与优化器状态恢复。旧头优先取原权重或同一作业归档，确实缺失时保留 blocked，不能再训旧头。避免无限等待已阻塞项。自然失败、接触、驶离和低分都保留，不能以成绩触发重跑。

## 训练与固定输入

- 适配 jobs.py、train.py、cache.py、native.py、predict456.py、dense.py、fm4.py、export.py。source=P14 从 OLD1314 加载，new 从 O 加载，virtual 加载其 parent 的 P14 权重，不能等待 virtual 的训练目录。旧代码对 root、joint、初始化等无具体头的状态记录需单独处理，避免把这些占位符传入 heads 表查找。推理服务分开管理 virtual 与 full，避免虚拟修正影响真实评测。
- 读 CSV 为字符串，调用下述函数。按 [retain.csv](design/retain.csv) 复用 17 个保留训练场景。沿用 P14 的列顺序和抽样，不能为了单训增加曝光量。

```python
from research.compatibility.p15_16.slots import materialize
slots = materialize(job, book, ts, learn.entries, rows("retain"), rows("order"))
```

- P15a、P15b 只改变 active，遮蔽位置仍前向、权重为零、分母恒为全局 8。P15a 每头 125 个激活源槽和 300 个 K；P15b 375 个激活源槽和 300 个 K。P15c 用 [order](design/order.csv) 搬移完整批次，新 k 取 1…100，学习率和 denoising_ids(4,k) 用新 k，训练随机流按新 seed，保存 source_step。P16b 按原 P14 时钟，四个位置各 125 个源槽。K 权重和真实 alpha/mass 沿用原值。
- 用 train 表的 padding_ref 获取对应 P14 组与顺序的实际逐 rank padding。涉及 P16 新分支时，若旧长度容纳不下，按同组同顺序能容纳新行的统一长度扩展，记录实际 padding 和原长度，保留有效 n 掩码。不要因 dense 备选分支改变 P15 的训练 padding。原训练循环按 P13b 或 group 取头的写法需要改为按 stage、group、seed 组合过滤。
- 复用 [P14 训练配方](../p13_14/results/scripts/config.json)。冻结 VLM 与动作专家前 23 层，只更新第 23–27 层、norm、action_out_proj。双 rank 各 4 槽，FP32 主参数、空 AdamW、零权重衰减、全局裁剪 1。原 tracking 损失，preserve=1、ns=4、cap=0。峰值 8e−6、预热 80、原 3000 步日程只取 k=1…100。保存 50、100 步权重与私有恢复状态。
- [dense](design/dense.csv) 按 branches 全部后缀决策，K=1、相位 0…9，各用 learn.denoising_ids(4,phase)。按 keep_panel 决定是否传入保留探针。已有 root 行按 branch、frame、phase 建引用，只补缺少的输入。新头仅需 50/100 两次观测。P16b 要测包括参考和替换的两个分支，不能把额外测量分支混进训练。root 的多行任务按分支表或任务索引分别写。
- [fm4](design/fm4.csv) 只对列出的新头第 100 步执行，48 个原输入、动作噪声 62001–62004、原生十步、固定视觉、文本与生成条件，只改变动作初始噪声。原 P14 参考和 P9 root 使用已有原始行。按帧共用前缀、分批轮换动作头，避免同时驻留全部模型导致显存不足。保存逐输入原值，不计算跨头偏移。

## P16a 实现细节

- 按 [menu](design/menu.csv) 获取分支，按 P12a 的 cases、branch_data、Q192 和 retain 建立同一坐标。Hᵢ=Hdataᵢ+I/4+0.6G，qᵢ、cᵢ 读原 q 和 d，G 为 17 个 retain Gram 的等权均值。原 [budgets.csv](../p10_12/results/P12a/budgets.csv) 直接提供每组 b_limit 与 r2_limit。用 p12.py 的 solve(H,q,c,G,b,r,tail=False)，float64，取得各分配 w_J。只求表内 7 个唯一分配。不能用每个候选自己的范数替代公共上限，不能直接拿 selector_rows 中的标量 D 当方向。
- 对每条替换计算 [virtual.py](virtual.py) 中 `delta_map(packed["C"], w_trial, w_anchor)`。同一投影差在两个训练顺序共用。保存求解状态、原始系数 w 与分配 ID。私有大矩阵不上传。数值问题记录 solver_error，不能回退为零差。
- 从 [links](design/links.csv) 指定的 P14 参考权重发起每次 virtual 回合。参考 [encode.py](../p789/results/scripts/encode.py) 的 hook，进入每次 _sample_actions 前清空列表。只记录该次原生十步 expert.action_out_proj 的输入，取实际 64 个动作位置。调用原采样器得到归一化 native 后，在原 action_to_traj 之前调用 `virtual_endpoint(native, inputs, delta)`，同一查询只修正一次。上一步的采样历史不混入下一次。不能重新训练、修改磁盘参数、对真实评测加 hook 或直接对已经解码的 xy 加差分。
- [anchor_inputs.csv](design/anchor_inputs.csv) 仅引用原 P14 对应 head、case、rep=1 的回合，不重跑预测基线。与 32 个虚拟回合、实际 job、终止、事件和原始输出一起固化。无需在服务器计算候选胜率或调用 decision；它仅供研究者后续按冻结规则判读。不得读取 P16b 的结果来生成 P16a。
- 虚拟轨迹与真实学生共享原生环境设置，按每次实际可见历史重规划。保留原 u、终点增量及修正后动作的逐查询数值，记录哪些轨迹来自 virtual。真正评测使用原模型 native 输出。可为两种模式启用独立推理进程。

## 自主评测、导出与 push

0、5 帧预热，第 8 帧首控，每 0.1 秒推进，5 帧重规划，eval_seed=0、原帧号噪声、单轨迹、原生十步、LQR、半反应交通。无专家、无在线换头、无额外搜索。P15b/P15c 对 c215 重点原样保留第 8–43 帧相对交通状态，包括可获取的车辆包围盒、航向、控制、接触类型和当前最近多边形距离。缺少的几何字段留空，不用轨迹偏差代替。提前终止的轨迹不补未来帧。匿名化对象 ID。

只提交 `research/compatibility/p15_16/results/` 下的相关实现和脱敏运行产物，按阶段推送到 main，不强推，不覆盖旧实验。

- `scripts/`、`plan/`　实现、参数、执行日程、原头引用、位置与分配、实际批次和设备匿名标识。
- `P15a/`、`P15b/`、`P15c/`、`P16b/`　每个新头的 slots、训练步、loss 各项、梯度范数、裁剪、更新量、学习率、快照编号、dense、fm4。每个闭环任务的 episodes、dispatch、queries、ticks、events、原生指标、终止与回退。
- `P16a/`　单独保存事前输入、求解行、虚拟回合与其终止、逐查询改变量、技术缺失和完成时间。不要与实际训练头读数混合。
- `status.csv`　每项任务 ID、阶段、source、seed、head、case、rep、mode、状态、进度、起止与简短技术原因。较大的 JSONL 以多份可单独解压的 .jsonl.gz 保存，建议每份不超过 3 MiB，便于读取。不要打包模型、外部特征库、原始图像、私有路径或凭据。

运行至可执行项结束，提交并推送代码和结果。最终仅回复已完成阶段、提交链接、结果目录和实际技术阻塞。
