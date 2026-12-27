# 服务器 Codex 持续执行单

你负责实现、运行、检查实验设计是否成立、统计分析、按门判定、持续派发、提交结果与最终研究总结。先读 [README](README.md)、[实验协议](PROTOCOL.md)和本页。全程只做这一轮。旧研究目录是只读来源。P29–P30 继续暂停。不要启动旧队列、历史审计、对外通知、额外训练或新域评测。不做哈希核验、校验和或文件完整性检查。正确匹配实验角色、同一历史、曝光与配对分母属于科学分析。

## 1　第一轮就建立可恢复的执行器

工作分支为 `IDayday/alpamayo-2-Edge---RL` 的 `main`。仓库根下执行。先以正常快进同步，保护工作区其他修改。旧 S1–S6 已 FINAL，旧控制器不会调度本轮。

```bash
git pull --ff-only origin main
```

本次提交是方案和执行规格。**先在服务器实现盲筛、数值判据、持久化控制器 `flow.py`、运行器 `scripts/run.py --resume` 和各任务 worker，随后立即运行，持续到 FINAL 或真实阻塞。** 本页命令为实现后的接口要求，启动时先创建尚缺的入口。 已有实现则原位接续。禁止仅提交脚手架后结束。实现时先完成 E1 导出、适配与调度，剩余适配可与已放行工作并行。参考[旧运行说明](../student_value/RUNTIME.md)和[旧脚本](../student_value/scripts/)，不要直接运行旧入口。按本轮协议实现新的判定函数，运行期不得改动已锁定的候选、协议或判据。若发现影响裁决的程序错误，保存证据，停止受影响节点，禁止事后修改门槛。

### 控制器约定

- `flow.py next` 只打印当前允许节点。首次为 E1 和 ADAPT。它不领取资源、不执行仿真、不发起网络操作。运行器持有进程级独占租约，按台账与正在执行的作业求差，以实际授权资源开足独立工作。不要同时起两个协调器。
- 每个 worker 在私有持久目录原子写进度。工作成功后由唯一协调器汇总脱敏记录和报告，以 `python flow.py finish NODE --note results/相对证据路径` 登记。NODE 替换为实际节点名。每次将本节点的阶段报告和无逐行数据的台账摘要推送至本目录下的 `results/`，正常 push 到 main。记录本地待发布状态，**未推送的节点禁止解锁下游**。断线先补推，不重复 finish。独立工作可继续。锁表与数据要先于下一批标签产生。冻结点不靠写事后时间戳代替。
- finish 计算 SCREEN、DISCOVER、HOLDOUT、READY、PRIMARY、REPEAT、FINAL 的数值条件。E1、ADAPT、四个训练节点及 E4A 是工作完成声明，只有实际产出相应材料才可登记。报错说明记录不满足实验语义，修复后重试同一节点。不得手改 ledger 伪造通过。未被放行的任务不投递。
- 每次进度事件后重读 next。若有任务在运行，继续监控退出、日志和资源并补位。若已经 FINAL，补推尚未发布的结题记录后正常退出。若只剩明确无法恢复的依赖，写 `results/BLOCKED.md`，逐项列已尝试、实测缺口、未花预算和精确恢复命令，再退出。下次仍从同目录、同台账执行 `python scripts/run.py --resume`。不要用定时循环重复开新课题。

### 固定依赖

| 节点 | 依赖、可并行工作及提交要求 |
| --- | --- |
| E1　ADAPT | 并行。E1a/b 旧证据复算与 E1c 盲筛独立。ADAPT 先做数据映射、CPU 复演、原生缓存接口、训练包和评测接口移植。使用历史实例做接口开发，不偷跑 D/V 或新端点 |
| SCREEN | 两项结束后，控制器生成至多 21 对及各自两个时刻。锁定私有 panel 并推送汇总计数。失败进 E4A |
| DISCOVER | 只用 SCREEN 中的对。不同场、分支和时刻可并行。先完成该支零替换基准。导出 D，生成 H/L/N 和预测并冻结。失败进 E4A |
| HOLDOUT | 冻结已推后，V 才能运行。与不看 V 的本地训练槽位构建并行。不得预训练。失败进 E4A |
| READY | V 通过后核对实验契约并登记六份任务、预算和资源队列。结构性不可执行进 E4A |
| H_1222251、L_1222251、H_1222252、L_1222252 | 四个独立 DDP 作业，资源足时同步，每个两 rank。资源不足优先同顺序 H/L。训练期间可准备仿真服务、已归档 N 的加载接口及统计程序 |
| PRIMARY | 四头全部完成后再开始六端点同批评测。不同场景块并行，块内按锁定顺序串行。完整 1,680 行后一次分析，不滚动看主效应 |
| E4A　REPEAT | E4A 在所有研究终止路径都要做。只有 PRIMARY 过门才同步开放 REPEAT。复测仍为全量同批。不得只挑变动大或输掉的场景 |
| FINAL | 所有已放行的 E4 任务完成后，结合台账结果提交最终报告与剩余预算。机器 outcome 是概要，文字结论必须按协议完整分流。停止并释放本轮资源 |

## 2　服务器端复用

- 继承已获授权的环境、设备和数据目录。保留 `P Y WE_MODEL NAVSAFE_ROOT NAVSAFE_PYTHON NAVSAFE_DATA_ROOT NRE_BIN` 等。将原 Student Value 私有 O 显式保存为只读 `SV_OLD_O`，新 O 用独立持久路径。新 R、CODE、OUT、SV 与旧脚本里的全局路径分别处理，不让旧式导入把结果写回其他研究。服务器原始记录均写在新 O。研究报告目录固定 `research/transferability/results`。台账与 worker 进度分离。禁止复用过期资源授权、身份或通知服务。
- A 从 `P/rcsd/rc102_long_1221/train/u10000/policy.json` 的 snapshot 取，B 历史诊断取 `Y/training/joint/result.json`。N 分别取 `SV_OLD_O/training/S2_1222251_N/3000.pt` 和 `S2_1222252_N/3000.pt` 或原发布记录指向的同一权重。只允许同一物理权重别名，禁止用同名其他训练代替。
- 按 `Y/reports/root/rows.json` 的排序键恢复 case，按 `Y/study/main/library.json` 中 `book['groups'][token][candidate]` 取 owner，`book['samples'][owner]['decisions']` 对齐真实决策，使用 tune.json、原特征库和 `Y/training/nearest/design.json`。用 [P1 行索引](../compatibility/results/P1/substitutions.csv) 的 case、idx、entry、program、tick 以及私有 `Y/bank/root/grid/<token>/<f>/<program>/<token>/plan_records.json` 定位历史，先筛允许字段。私有 owner 和真实时间优先，不能根据表中行号推断分支。
- 参考 [cache.py](../student_value/scripts/cache.py)、[features.py](../student_value/scripts/features.py)、[原生预测](../compatibility/p27_28/results/scripts/predict456.py)。先用原生同历史 A 计划，次选完整感知输入、原生 KV 和去噪缓存。旧 OLD2728 与原 `O/features`、EMBED_CACHE、LOCAL、FEATURES 来源只读。训练裁剪 KV、B 的中间状态、近似代理不能替代 A 原生规划。缺计划只补这条历史的冻结前向；缺 KV 优先同帧已留图像。缺原始历史且不能无损重建，报告阻塞，不拿相邻帧填。键包含分支、绝对帧、真实历史、观测预处理、父头、一般种子与动作 offset、角色、执行定义。不同 offset 仅共享冻结条件。
- 参考 [trunk.py](../compatibility/p789/results/scripts/trunk.py)、[专家调度](../../rc102/teacher/plugin/rc102_tree.py) 的前缀、控制器与交通状态。以 A 轮合格条件为准。只在 CPU 单线程且无 CUDA 上下文时复制模拟状态，否则独立从头复演到同一帧。替换使用真正的原生计划、坐标/时间约定及控制器。无需新观测时关闭渲染，t+5 起按实际状态在线执行专家。缺少局部时序只补对应窗口，禁止扩展成全量搜索。旧脚本含历史写入、校验或其他实验副作用时只移植纯计算。

## 3　训练和自主评测

- 复用 [prepare.py](../student_value/scripts/prepare.py)、[train.py](../student_value/scripts/train.py)、[实际配方](../student_value/results/S1/engine.json) 和 [N 账目](../student_value/results/S2/training/exposure.csv)。每头从 A 独立初始化新优化器。固定原视觉编码及动作头较早的各层，更新最后五层、末端归一化与输出投影。tracking，preserve=1，cap=0，原生十步中的四个去噪位置轮转。两 rank 同步，FP32 master、fused AdamW、零权重衰减、全局裁剪 1、峰值 8e−6、预热 80 步、末 900 步余弦降至 20%。3,000 步，每步全局 5 个修复池位置（含前缀）及 3 个保留槽，每头分别 15,000、9,000。用实际槽位与分配核对实验契约。不得替换成其他阶段的保护或本地训练损失。
- 每 500 步及终点原子发布两 rank 的主参数、发布参数、优化器、随机状态、模式和采样游标。从最近共同提交步续跑，训练预算按有效更新和实际重做分别报告。禁止恢复到不同的初始化、臂或训练顺序。复用同语义训练结果须登记别名，不增加独立样本数。
- 基于 [native.py](../student_value/scripts/native.py)、[edge_adapter.py](../student_value/scripts/edge_adapter.py) 移植常驻模型和渲染。NavSafe 原生 10 Hz，0、5 帧预热，8 帧首控，每 5 帧重规划，十步采样，每次一条，评测 seed=0，action_offset=0。每回合从根重置交通、历史、控制器和随机状态。禁止重放策略输出或专家接管。
- 固定块为（批次、顺序、场景）。case 升序从 0 编号 q，顺序编号 s=0,1，首评/复测 b=0,1。三臂 H,L,N 循环左移 (q+s+b) mod 3 位，块内同一运行通道依次执行。推送 DISCOVER 时锁定两批位置；只有取得资格才启动对应批次。任务号含批次，禁止以旧回合顶替。低分、碰撞、死锁及驶离均属正式结果，不重试。技术错误保留全部尝试与原因，只修复受影响任务或无效块，事先标明重跑范围。
- 全局资源租约管理 GPU、CPU、渲染通道和端口。根据可用资源分批补位，禁止越权占用或终止其他进程。调度器中断先停投递，回收本轮服务，重新接续时依据活动进程和租约识别未完成任务。工作量到上限时停止扩展。故障不得降级为“实验不支持”。

## 4　结果接口和裁决

以下完整记录相对本轮服务器私有工作区的 `results/`。GitHub 只发布无敏感信息的阶段报告、汇总和进度。CSV 用 UTF-8 和表头，匿名 case/drive 使用历史字符串，分支号为场内非负整数，布尔字段 0/1。所有原始数值用未舍入精度。第一阶段可并行导出下列材料。

| 路径 | 内容 |
| --- | --- |
| E1/history.csv、E1/states.csv、E1/REPORT.md | 旧分组、拟合与自主交叉、可达性和偏离分解、折外误差、有效分母、缺口 |
| E1/eligibility.csv | 每个同入口预筛对一行，必含 `case,i,j,t1,t2,reason`。通过用 ok，首个排除原因用 prefix（真实前缀不同）、identical（别名）、windows（窗口不足）、exposure（已知不平衡）、ineligible（非合格教师）。排除行时刻可留空，另列具体证据。不得用排除码掩盖系统故障 |
| ADAPT/REPORT.md | 私有来源的匿名映射、动作和观察语义、资源与缓存策略、复用/待补工作量。在服务器保存适配与调用记录 |
| E2/nominal.csv、E2/discovery.csv、E2/holdout.csv | 名义重放每支一行，含 `case,candidate,status,fallback,same_termination,contacts,max_e`，max_e 取两窗合计 40 个偏差的最大值。后两表每个分支每窗各一行，必含 `case,candidate,tick,offset,status,fallback,e1,…,e20`，offset 分别 0 和 20271228，成功执行为 done、0。e 为协议定义的 20 个逐帧数值。另存实际动作、物理事件、各分量和来源 |
| E2/frozen/、E2/REPORT.md | SCREEN 锁对，DISCOVER 锁定 H/L/N、预测与两批位置。门后导出逐对留出命中、简单基线、消融、来源敏感性与判定 |
| E3/contract.csv | 六行，`id,parent_A,recipe,assignment,slot_stream,role_stream,available`。id 例如 N_1222251，其余字段为根据实际来源、配方、分配、时钟、角色和可用性导出的 0/1。零值必须有不可恢复原因。不得整列手填通过 |
| E3/training/ | 分配、匿名头和来源、按步/每 rank 曝光汇总、损失、恢复点、资源及运行记录。训练节点完成须实际发布对应终点 |
| E3/episodes.csv、E4/repeat.csv | 每批 1,680 行。必含 `case,drive,arm,order,step,mode,eval_seed,action_offset,DS,score,success,strict,fault,termination,contacts,status,fallback`。arm 取 H/L/N，order 为完整训练顺序，step=3000，mode=autonomous，score 等于 DS。再附批次、块、位置、实际头、来源、路线、到达、尝试与技术状态 |
| E3/REPORT.md、E4/REPORT.md、FINAL.md | 自动判据和独立分析并列。给出分组贡献、配对区间、修复/丢失、估值误差范围、跨学生覆盖、首个失败条件、研究建议、已用与未用预算、证据链接。未运行处注明跳过原因 |

控制器 `flow.py` 应在私有台账里保存 SCREEN.panel、DISCOVER.panel、DISCOVER.allocations、HOLDOUT.checks 和 PRIMARY/REPEAT.effects。分析直接消费这些字段，不依赖手抄百分比。若训练门未开，E4A 仅分析已产生的证据。独立写出对预测何处失效的判断，但不能用解释覆盖数值判定。

每次只暂存本轮的阶段报告和汇总进度。代码、候选明细、逐行记录、私有观测、真实 token、完整路径、权重、KV、密钥和设备信息留在服务器。禁止覆盖并行提交、强推或重置他人修改。阶段推送遇到远端推进先正常同步并保留双方工作。最终汇报提交链接、实际停止节点、是否值得替换 N、证据局限与下一研究问题。

## 5　执行器验收要求

实现时把服务器私有工作目录设为运行根，仓库根单独传给数据适配器。开始真实探测前用合成数据走以下分支，不将模拟输出计入研究结果。

1. 空台账只允许 E1、ADAPT。任一未完成不能 SCREEN。覆盖 5 场或仅 3 条 drive 时跳到 E4A 和 FINAL。未解锁的节点即使被直接调用也不能运行。
2. 无替换最大偏差 0.02 可进入发现，超过 0.02 先恢复基准。检测缺失、重复、错误随机流，不能丢掉该行再算。
3. 用 12 场测试留出。其余条件都满足时 8 场同向允许通过，7 场同向未过。完整命中与只看初始误差的命中相同，消融条件未过。锁表后调换 H/L 应拒绝。
4. 复用旧 S2 记录测试原配对统计，原 BASE−N 和 BASE−AMOUNT 显示到三位小数应为 +0.287、+2.063 DS。仅用于统计程序回归测试。新 H/L 禁止冒用旧成绩。
5. 任一头缺失或有效评测少于 1,680 行不得产生主判定。单项稳定、双项通过但修复减少均不开复测。双项稳定且修复不减可同时运行 E4A、REPEAT。两者完成后 FINAL，重复启动不追加任务。
6. 在发现锁定后、训练断点后和本地提交待推送时分别模拟中断，恢复后不重复采样、不越级读取留出、不另开新顺序。全程记录可用、在用、剩余预算。
