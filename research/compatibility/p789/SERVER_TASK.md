# 服务器 Codex 一次执行 P7、P8、P9

只实现代码、运行三阶段并将脱敏代码及原始结果 commit 和 push。不要分析、解释结果、比较方法、统计胜率、画图或写报告。不要计算或核验哈希，不做文件校验、校验清单、完整性审计、测试套件或事后复验。历史文档和脚本仅供复用接口，禁用相关校验链。保留正常的服务器授权、设备租约、STOP/PAUSE 和断点恢复。

## 1. 一次准备，三个阶段都执行

同步 IDayday/alpamayo-2-Edge---RL 的 main，保留工作区未提交内容，必要时另用 worktree。只按本单、[阶段定义](README.md)和[方法参数](METHODS.md)执行。不要把代码规划、生成表格或启动后台进程当作完成。

从原服务器作业沿用 P、Y、OFF、NAV_ENV、WE_MODEL、EMBED_CACHE、LOCAL、FEATURES 和渲染服务。自行在原实验盘定位 OLD（P1–P3 私有输出）、OLD456（P4–P6 私有输出），另设 O 为本轮独立私有目录。旧目录只读，不能把 OLD456 当作新的 O。以下命令从仓库根执行。

```bash
export R="$PWD"
export PYTHONPATH="$R${PYTHONPATH:+:$PYTHONPATH}"
export CODE789="$R/research/compatibility/p789"
export OUT789="$CODE789/results"
: "${O:?choose a private P789 run directory on the experiment volume}"
mkdir -p "$O/plan" "$OUT789/scripts"
python3 -m research.compatibility.p789.plan "$O/plan"
```

初始 CSV 已放在 [design](design/) 中，也可直接使用。续跑使用同一 O 和作业状态，不重复已完成的任务。新建 `results/scripts/` 下的服务器适配器与统一入口 run.sh，提供 p7、p8_candidates、p8_select、p8_fit_eval、p9_rules、p9_fit_eval、export 和 all 模式。实现后实际执行 `bash "$OUT789/scripts/run.sh" all`，不要只写入口。P9 不依赖 P7/P8，可在有空闲资源时独立开始。

### 资产和接口

| 所需资产 | 复用位置 |
|---|---|
| root、P3 单训与联训 | OLD/A/root.json 中 snapshot 和 OLD/heads/头名/head.pt |
| P5、P6 头 | OLD456/train/头名/100.pt，半程为 50.pt，必要时用原作业归档副本 |
| 原生计划、事件与映射 | OLD456/native/原 job/运行目录/results 下的 plan_records.json、事件和环境记录，公开 [episodes 表](../p456/results/plan/episodes.csv) 只作索引 |
| 候选与缓存 | Y/study/main 下的 library.json、tune.json、proxy.pt，Y/training/local/design.json、Y/features、已有暂存特征、learn.py、tracker.py |
| 案例、加载、训练 | [jobs.py](../p456/results/scripts/jobs.py)、[cache.py](../p456/results/scripts/cache.py)、[train.py](../p456/results/scripts/train.py)、[dense.py](../p456/results/scripts/dense.py) |
| 评测、预测与控制 | [native.py](../p456/results/scripts/native.py)、[predict456.py](../p456/results/scripts/predict456.py)、[edge_adapter.py](../p456/results/scripts/edge_adapter.py)、[episode.sh](../p456/results/scripts/episode.sh) |

按 Y/reports/root/rows.json 的原排序从 1 建 cNNN 到 token 的映射。原分支为 book["groups"][ts[case]][idx]，idx 从 0 开始。旧 jobs.source 和 checkpoint 会把 p8、p9 错分进 P3，必须在新适配器显式按 source 选择旧目录或新 O/train。不能整套启动任何旧 workflow、预检、验证、发布、复现实验流程。旧脚本有顶层初始化和固定路径，只取需要的运行函数。

## 2. P7 先跑无训练的连续交接

1. 按 p7_jobs.csv 的 72 个物理任务执行，[p7_logical.csv](design/p7_logical.csv)保留条件到实际 job 的映射。相同源头优先共用一条模拟主干。专家接管后从当前状态重新规划，绝不沿用未来学生计划。P7 不执行原生 full 学生复评，不训练新头。
2. 首选完整模拟器快照。否则利用已存本次学生计划的 selected_ego 逐步驱动模拟器到各切点，连续推进控制器、半反应交通和专家历史。缺实际计划或不能恢复时，加载本头从帧 0 按原生设置真实重放。原生重放要在闭环中更新观测。不可把公开 CSV、相机索引或父头未来图像当作可恢复状态。
3. 参考 [rollout.py](../../../rc102/teacher/rollout.py) 的无渲染 CPU 环境、[branches.py](../../../rc102/teacher/branches.py) 的 step_to 和 score、[rc102_tree.py](../../../rc102/teacher/plugin/rc102_tree.py) 的专家调度及 [sim_search.py](../../closed_loop/sim_search.py) 的状态接口。单线程纯 CPU 且没有 CUDA 上下文时才可使用 forked。GPU 预测进程独立。专家派发在原生 planner/evaluator 处完成，原 p456 的 load_before_query 只能换学生头。用真实到达的历史更新 DriveRL 感知；R 采用原右向 PDM 配置。不要调用旧 branches.run、leaf、quality 或成功早停搜索。只使用本轮指定时钟与门槛。
4. 真实运行遇到切点前终止、服务回退、缺权重、无渲染历史时逐项留状态，保留失败与已完成记录。故障只恢复受阻任务，不能按成绩重跑。

## 3. P8 生成候选，训练前固定选择，再训练唯一新头

按 [README 第 3 节](README.md) 的 p8_proposals.csv 生成 16 条程序。P8 从父前缀 148 帧开始，不能把 P7 的学生前缀复用为父前缀。独立保存候选 pool、来源、实际 actor 时序、自然终止和各项准入字段。只为规定的最多 8 个新程序生成 overlay，优先用已有父前缀/图像特征和原生进程。不要重新生成全 A 库。

按 [METHODS](METHODS.md) 写选择器。先产出 selector_rows.csv 和 choices.csv，再运行下列命令生成实际训练与评测表。若部分方法因运行错误确实无法选择，单独记录阻塞，其余按可获得的选择运行。若整个 P8 无法分配，跳过 bind，仍继续 P9。

```bash
python3 -m research.compatibility.p789.plan "$O/plan" --choices "$O/P8/choices.csv"
```

- p8_assignments.csv 是方法到实际 head 的对应表，p8_heads.csv 每个头只一行。source=P3/P5 只引用旧权重，source=new 才发训练作业。先固定选择，不能按测试结果重新运行选择器或增加候选。新轨迹不同于原专家，不能只替换标签却沿用错误的未来特征。
- p8_episodes.csv 中 reuse_job 非空直接引用已有原生 full，写原阶段与回合编号，不重新启动。其余按唯一 job 各跑一次。共享头只评一次表中指定的各场各重复。每次是独立环境，关闭专家、在线替换、候选重排与额外后处理。

## 4. P9 固定两组，不扩搜

按 p9_panel.csv 和 METHODS 读取 P1 样本及内积，先保存 15 组固定规则的前向输出。训练只用 train=1 的两组，选择分数不决定是否运行。按 p9_heads.csv 启动全套 16 个新头。P9 重新映射保留池，不能照搬 P3 单训头，不能把 d30、d42 或 12 个探针混入 K。按 p9_episodes.csv 跑全程，非空 reuse_job 直接引用，P9 与 P8 不能共用单训权重。缺少某种辅助分数时按规则记缺失，不能换组或停掉独立可跑的任务。

## 5. P8/P9 训练与观测共用接口

```python
from research.compatibility.p789.slots import materialize
# head_row 是 p8_heads.csv 或 p9_heads.csv 的一行，overlay 对 P9 为空
rows = materialize(head_row, book, ts, learn.entries, overlay)
```

- [slots.py](slots.py) 解码原 wide1 抽样分位，保持 k、rank、slot、phase 及有效掩码。不要直接套用旧 stage=P5 的 materialize，它会跳过 B 的重映射。新 mix_* 的 row 用 overlay 查找，不能按 cNNN-idx 解析或误当保留行。缓存加载、length、sample、dense.panel 都要增加 overlay 路径。P9 每一顺序的 8 头用同一 K 日程，B-only 的 A 零权占位固定 c205-0。P8 新 B-only 沿用 c242-7 零权占位。
- 每个新头从相同 RC102 和空 AdamW 状态开始。冻结 VLM 与前 23 层，训练动作专家 23–27 层、norm、输出投影。FP32 主参数、零权重衰减、全局裁剪 1。双卡全局 8 槽，5 修正 + 3 保留，缺席槽前向后乘 0，仍除以 8。按阶段、顺序统一各 rank 的 padding，涵盖该组所有臂和探针，保持 n 掩码。复用既有头时记录原 padding 来源。K 权重按抽样规则使用一次。
- 真实 tracking 损失同 [原配方](../p456/results/scripts/config.json)，preserve=1、ns=4、cap=0。使用 learn.rate(k,cfg)，峰值 8e−6、80 步预热、原总长 3000，仅执行 k=1…100。保存第 50、100 步和可恢复优化器状态，按原逻辑恢复随机流。不得从提案头、P2 预热头或旧 100 步头续训。
- 做 [METHODS 第 4 节](METHODS.md) 的逐帧 dense 和固定输入 K=4 采样。分块轮换同一批特征上的头，重复输入直接引用。新生成的旧成功控制观测只留原始值。原生评测使用服务器原有授权节点和独立端口，监控每个任务至正常终止或记录具体技术阻塞。

## 6. 归档与 push

只提交 research/compatibility/p789/ 下本轮代码与结果。原始明细可压缩分片，所有索引用匿名 ID，不提交私有路径、权重、图像、特征、凭据、校验文件或分析报告。

| 位置 | 内容 |
|---|---|
| results/scripts/ | 实际运行的脱敏入口、适配器、生成与选择代码、启动参数 |
| results/plan/ | 实际任务与复用映射、选择到 head 的对应、原任务 ID。初始不变表可引用 design/ |
| results/P7/ | episodes.csv、handoff.jsonl.gz、ticks.jsonl.gz、events.jsonl.gz；含 source、prefix_mode、cut、actual_cut、actor、专家时钟、切换前状态、原生指标和运行状态 |
| results/P8/ | proposals.csv、候选时间线、实际入库的 decision/target/valid/prob、selector_rows.csv、choices.csv、训练与评测明细 |
| results/P9/ | rule_inputs.csv、rules.csv、保留池匿名映射、训练与评测明细 |
| results/status.csv | stage、job、head、source、状态、起止时间、实际步数、设备数、是否复用与运行错误 |

P8/P9 各保留 slots.csv.gz、steps.jsonl.gz、checkpoints.csv、dense.jsonl.gz、fm4.jsonl.gz、episodes.csv、queries.jsonl.gz、ticks.jsonl.gz、events.jsonl.gz。若某项完全复用，给对应来源表即可。训练留每槽的角色、有效位、损失分项和优化器逐步原值。评测留 case、head、rep、seed、success、goal、DS、route、contacts、attributed、comfort、termination、terminal_frame、fallback、status。中断能续就续，技术失败保留原行，禁止伪造缺失值或只交成功样本。

仅暂存本轮改动。推送到本仓库 main，若分支受保护或出现分叉则推独立结果分支，不强推，不覆盖用户工作。最终只回复分支、提交链接、结果目录和未能执行的技术项，不撰写分析。
