# 服务器 Codex 执行单 · P13a–c、P14a–b

在 `IDayday/alpamayo-2-Edge---RL` 的 main 实现、运行全部五个阶段，等待结束后将脱敏代码与原始记录提交并 push。适用文件为本单、[实验定义](README.md)、[固定表](design/)、[plan.py](plan.py)、[slots.py](slots.py)。历史材料只用来复用接口、权重、运行设置与缓存。

**执行范围**　只实现代码、运行实验、导出原始结果并推送。不要做数据分析、方法比较、汇总、显著性检验、作图、结论或报告。不要计算或核验哈希，不校验文件，不生成校验清单，不跑预检、测试套件、完整性审计或事后复验。保留原有设备授权、锁、STOP/PAUSE、断点恢复和必要的运行异常处理。仅运行本单，禁止启动 P12b、3,000 步长训、新提案、额外种子、全库重算或完整大评测。

## 1　接入与资产

同步 main 并保留用户已有修改，必要时另建 worktree。复用原作业环境、授权设备、渲染与推理服务。从原服务器实验目录或作业记录定位以下私有资产，旧目录只读。为新实验在原实验盘设独立 O。保留原 P、Y、H、H15、OFF、NAV_ENV、WE_MODEL、EMBED_CACHE、LOCAL、FEATURES 等运行变量。

| 来源 | 权重与输入 |
|---|---|
| RC102 | `OLD/A/root.json` 内 snapshot，每个新训练头从此加载 |
| P3 | `OLD/heads/<head>/head.pt`，wide1 系列 |
| P5 | `OLD456/train/<head>/100.pt`，c140 的 #12 和 #14 |
| P8 | `OLD789/train/<head>/100.pt`，c140 × Mix-S |
| P11 | `OLD1012/train/<head>/100.pt`，c242 × Mix-S 及原 c140 × #14 去 193 头。OLD1012 为上轮 P10–P12a 的私有 O |
| 原始样本 | `Y/reports/root/rows.json` 排序从 1 建 cNNN 映射，`Y/study/main/{library.json,tune.json}`、`Y/features` 及旧特征缓存，原 learn、tracker 和 `Y/training/local/design.json` |
| 新实验 | `O/train/<head>/{50.pt,100.pt,resume.pt}`、`O/native/<job>` 等。插值头用独立文件，不能写回父头或旧头 |

[上轮脚本](../p10_12/results/scripts/) 可复用。将需要的函数适配到当前 results/scripts，不整套运行旧入口。缺个别旧资产先使用同一作业归档，无法取得则记录具体 blocked 及原因。不能补训旧头、另选候选、用其他头替代、无期限等待上游或把技术缺失记为低分。其他能跑的任务继续执行。

## 2　入口和运行次序

目录设好后从仓库根执行。O 先设成服务器实验盘上的本轮私有输出目录，恢复时沿用同一目录。

```bash
export R="$PWD"
export PYTHONPATH="$R${PYTHONPATH:+:$PYTHONPATH}"
export PLAN="$R/research/compatibility/p13_14"
export OUT="$PLAN/results"
mkdir -p "$O/plan" "$OUT/scripts"
cp "$PLAN"/design/*.csv "$O/plan/"
```

首次运行直接采用已提交 CSV。若要从原 P12a 的前向行生成同一输入，只需 `python3 -m research.compatibility.p13_14.plan "$O/plan"`，与复制二选一。续跑不覆盖已有状态。实现 `results/scripts/run.sh`，提供 p13a、p13b、p13c、p14a、p14b、export、all 模式。实际执行 `bash "$OUT/scripts/run.sh" all`，不能仅提交生成器、排队或启动后台进程就结束。

| 输入表 | 调度方式 |
|---|---|
| [heads](design/heads.csv) | 表内 source 明确决定加载位置。interpolate 仅做一次参数插值。不得按头名误归类 |
| [train](design/train.csv) | 唯一训练队列，26 行全部从 root 训练 100 步，按 stage、seed 分组。历史头和插值头不发训练任务 |
| [episodes](design/episodes.csv) | 唯一闭环队列，252 次 full，另 8 条 swap。按 block、position 调度，按 job 断点续跑 |
| [dense](design/dense.csv)、[fm4](design/fm4.csv) | 按行发观测任务，原始权重与已完成记录能复用则写引用；FM4 不由头名或角色自行扩表 |
| [mask_pairs](design/mask_pairs.csv) | 193 与等量删除的固定配对，按 template、k、rank、slot 关联。实际置零用 slots.py |
| [scores](design/scores.csv)、[choices](design/choices.csv)、[aliases](design/aliases.csv) | 已冻结的先验预测与方法同头映射，只引用。不得根据新分数重排、重复训练、扩菜单或用虚拟 w 初始化权重 |
| [retain](design/retain.csv)、[keep](design/keep.csv) | P14 的 17 场保留训练池、原 48 个固定输入探针，二者用途分开 |

- P13a 和 P13c 只需旧头。可与训练队列并行。P13b 按顺序准备原头、去 193、等量删三个条件，尽量先排相同资源下的成块评测。P13c 仅做既定 8 次换头。
- P14a 和 P14b 合并安排同组训练、padding 和评测。每个 D 组只训练本组的四个场景。按 group × seed 轮转，相同 block 内即使 stage 不同也在一起评测。六种规则只按唯一物理头计任务。不得把 12 个场景合并到一个训练头。按步骤完结导出，不依赖已见分数决定是否继续。
- 充分复用帧、特征、固定输入及推理服务。调度器复用已有完成状态，同一任务只运行一次。自然失败、离路、碰撞和提前终止均为有效实验数据，禁止按成绩重跑。

## 3　必须适配的上轮代码

1. **jobs / cache**　从 heads 表分派 checkpoint，显式识别 P11 来自 OLD1012，p13/p14 的 new 来自 O。上轮 source() 会把 P11 指向当前 O，其他新头归为 P3。P13a 的两种 Mix-S 只用旧权重，无需重做 P8 试开或渲染。训练、dense 不用 mix 新分支，不需要强依赖 OLD789/overlay.json。
2. **插值**　`p13a_1222241_c140_12_alpha085` 的 parent 指向 `p5_1222241_ABp`。冻结块及非浮点缓冲取 root。对原训练子集用 FP32 计算 root + 0.85 × (parent − root)，再转相应推理精度。使用同一插值头做表中 full 和 FM4。不要做闭环搜索、系数选择或轨迹插值。
3. **训练槽位**　CSV 按字符串读，使用下列调用。P13b 按历史 wide1 槽位和 P5 映射，B-only 保留零权 A 占位。AB 去 193 已有 P11c 权重。P14 从 wide1 的抽样序列继承每步 5 个源槽和 3 个 K，按 rank/slot 顺序对 4 个位置循环，一头共 500 个源槽，每个场景恰好 125 个含原 before 规则的曝光。用 17 场 K 池和原采样分位，位置、K、去噪相位同组同顺序共用。按行保留原采样字段，不做额外派生摘要。

```python
from research.compatibility.p13_14.slots import materialize
slots = materialize(job, book, ts, learn.entries, rows("retain"))
```

4. **train.py**　替换 p11_heads 和 P11c 专用逻辑。双卡各 4 槽，FP32 主参数，空 AdamW，零权重衰减、全局裁剪 1。只更新动作专家第 23–27 层、norm 和输出投影。沿用 [原配方](../p10_12/results/scripts/config.json) 中的 tracking 损失、preserve=1、ns=4、cap=0、原 learn.rate(k,cfg) 总长 3000、预热 80、峰值 8e−6。只运行 k=1…100。失活项照常前向后乘零，全局除以 8。保留原 n 掩码，原 alpha/mass 只用一次。50/100 步保存权重与可恢复状态。P13b 的 padding 沿用 control_head 每个 rank 的原值，P3 无原 padding 时使用原同顺序成组计算方式并记录来源。P14 在组内同顺序共用能容纳全部分配和探针的逐 rank padding。不得用新增跨臂探针改变 P13b 的原训练 padding。
5. **dense.py**　直接解析 dense 表的 branches，不按 role 字符拆分。P14 对同组实际使用的备选分支使用相同探针，含该头未选的分支，训练只使用 train 表列出的 4 条。原 decisions 完整后缀，保留 193 和伪删除帧。按 keep_panel 决定是否传 keep，K=1、phase=0…9 和原 denoising_ids(4,phase)。root 读数已在 P4 等已有同条件记录中出现的可按 branch、row、phase 建引用。root 只有一个权重，3 组任务使用各自的分支集合，任务键不能仅用 head/step。
6. **fm4.py**　沿用 H 的原始输入，12 场各 4 帧。按表加载各源头，原生十步 FM，固定视觉、文本条件和生成历史，只换动作初始噪声 62001–62004。相同输入重用前缀。root 引用 P9，P13a 的原头及 P13b 旧 AB 引用 P8、P10、P11。P3 单训 B 若已有同输入的 FM4 直接引用，缺的再补。不可用去噪相位代替独立动作噪声。
7. **native.py / predict456.py**　上轮白名单和 `dict(r, initial_head=r["head"], swap_before_query="")` 会丢失换头设置。使用 episodes 中实际字段。复用 [load_before_query](../p456/runtime.py) 在 frame=0 加载 initial_head，仅 swap 在 f=148 或 173 预测前切换为 head。两边均为学生，不能启用旧 proposer 模式。切换时只换动作头参数，保持真实模拟状态与跟踪器历史，记录实际事件。切点前自然终止标 prefix_ended。每次 full 都从头独立重置，只使用指定学生，禁止专家、重排或补救。0、5 帧预热，8 帧首控，0.1 秒每步、每 5 帧规划，eval_seed=0、原帧号噪声、原生十步、单轨迹、LQR、半反应交通。
8. **dispatch / export**　上轮硬编码的头、任务索引、路径和阶段需替换为本轮表。整块分派给同一 worker/lane，块内按 position 顺序串行，块间并行；第二轮逆序已在表中。P13c 尽量与同 rep 对照相邻。保留实际 worker 匿名标识、lane、启动时间、attempt 和执行顺序。单项技术阻塞时为其留状态，继续可执行的独立任务。

## 4　原始数据与推送

在 `research/compatibility/p13_14/results/` 下按以下结构提交。本次运行代码和实际记录可分批 commit、push 到 main。只提交本任务改动，不强推。禁止上传模型、优化器、特征、原始图像、令牌、服务器私有绝对路径或凭据。原始数值大表可分片压缩 csv.gz / jsonl.gz。

- `scripts/`、`plan/`　实际代码、运行参数、任务表、同头映射、历史来源引用、插值系数、训练日程和资源批次。
- `P13a/`、`P13b/`、`P13c/`、`P14a/`、`P14b/`　相关 episodes、dispatch、原生 metrics 与 breakdown、逐帧 queries、ticks、速度、命令、位置、航向、ego_dev_m、接触、回退、事件及终止。P13c 留起始头、切换前状态、实际切点及加载事件，和自主 full 分开。
- 对新头保存 slots、rank、pad_length、原 active、实际掩码与配对索引、训练逐步 loss/各项/梯度范数/裁剪/更新量/学习率/去噪位置、快照编号。dense 与 FM4 按 head、branch、case、frame、phase 或噪声 seed 保存逐输入原值、控制、速度、有效掩码与对应目标。不要计算跨方法差或汇总。
- `status.csv`　每个任务的 stage、job、head、case、seed、rep、block、mode、source、state、progress、时间，以及受阻任务简短技术原因。保留同源引用，不重复上传旧数据。

最终仅回复完成的阶段、GitHub 提交及结果链接、尚存的技术阻塞。无需分析结果或提出后续建议。
