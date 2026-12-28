# 服务器 Codex　持续执行与接续

本轮唯一工作目录是 `research/closed_loop_correction/`。在 IDayday/alpamayo-2-Edge---RL 的 main 上先读 [README](README.md)、[G1–G2](PROTOCOL.md)、[G3](LEARNING.md) 和本页。负责实现、运行、分析、判定和提交。研究方向已由本轮授权，旧 F 的建议作为安全分析背景，不能让旧控制器排新任务。旧文档只提供数据与实现参考。禁止启动旧队列、P29–P30、新域、部署、外部通知或额外实验。不核验哈希、校验和或文件完整性，不做历史文件审计。实验角色、动作、状态、分母和配对是否符合协议是必要的科学检查。

## 1　首次启动与恢复

在服务器仓库根目录快进同步，保留已有未提交修改和其他人的任务。若同目录已有本轮运行，接续其主控与台账，绝不启动第二份。

```bash
git pull --ff-only origin main
python research/closed_loop_correction/design.py
python -m unittest discover -s research/closed_loop_correction -p 'test_design.py'
```

方案提交只含文档、只读设计函数及其测试。先实现或接续本目录下的 `flow.py`、`scripts/run.py`、数据适配、仿真/训练/评测 worker、判定及脱敏导出。下列是需要实现并实际使用的接口，不能因首次缺脚本停工。只读入口不启动任务，真正执行由唯一主控负责。

```bash
cd research/closed_loop_correction
python flow.py next
python scripts/run.py --resume
```

实现最小可运行的登记、分叉与汇总后就启动前置工作，同时完善后续适配。用固定输入测试提前终止、同一任务别名、时钟、动作噪声对齐、双段删减、无合格窗口、阈值等号、反向与风险否决、重入不重复、缺一端点拒绝判定。测试不产生正式回合。不得只推脚手架或只投递任务就结束。

## 2　依赖与并行

| 节点 | 允许并行和严格前置 | 交付与解锁 |
|---|---|---|
| INDEX、SIM、LEARN | 首轮并行。INDEX 生成盲名单和历史命中。SIM 移植回溯、学生实时交还和交通状态。LEARN 恢复 N 分区、动作标签适配、统计测试与同批评测器 | INDEX+SIM 完成后推 LOCK0。LEARN 不阻塞干预，不能提前训练或评新头 |
| LOCK0 | 冻结 46 场、X/Y、入口、顺位、时钟、随机源、父角色及同义任务表 | 发布聚合名单、复用计数和本轮决策规则。发布成功才开始 d |
| G1_d | 不同场景并行。同场先 1，再按条件并行 2、3，最后按条件 4 | 该场全部需要的 G1 任务有效，才能在私有台账中固定代表或失败父轨迹。若已确定 G2 父轨迹，立即派发该场 G2，不等其他场 |
| G2_d | 固定该场父轨迹与 g 后，窗口和第二专家并行。只有 Q 格补做必要对照，优先查同义历史；使用轨迹的自然历史，不跨分支拼接 | G1/G2 发现合并为一个发布批。S、R 和机制事件逐场封存，空组照常归档。不得按返回先后截断 |
| LOCK1 | 全部 d 完成。冻结 S/R、配对轨迹、机制类别、v 计划、B 窗口算法、可能的任务编号、对比方向和评测位置 | 必须先推冻结摘要再看 v。S、R 为空时直接作空判定。禁止先运行后补冻结时间 |
| G1_v、G2_v、PREP | 两组 v 可并行，各场与控制分支可并行。PREP 只做已有样本映射、训练时钟和预取，不接触 v 结果。此时不生成正式训练头 | 记录全部 v 分母与逐项门值，发布 GATES。无训练资格直接 FINAL。仅当 R 过门才派发 B 的局部查询 |
| LABEL、B_LOCAL | 获准组的 d 观测和控制标签并行生成。B_LOCAL 只在重复路线运行，按预定真实历史生成局部对照。合并 LEARN 的适配结果 | 用全 R 冻结 R_B 及是否达到 B 条件。单段路线无 B。生成 READY，逐臂逐顺序列明来源、角色、覆盖、步数、更新和评测上限 |
| READY → TRAIN | READY 必须完整并推送，才能运行新训练。各臂两顺序可同步，每作业 2 rank。有限资源优先同一顺序 D、C，其次 B。训练时可以预热评测环境 | 3,000 步实际端点全部就绪，再推 TRAIN。旧 N 权重只读，未授权新训 N。无训练资格不进入此节点 |
| EVAL → DECIDE | TRAIN 发布后才全量同批评测。块间并行、块内轮换串行。全部 560 个场景×顺序块完成才一次性解盲计算 | 执行 LEARNING 的局部、全量、反向、风险和分流。禁止边看效果边停、补臂或换主指标 |
| FINAL | 所有科学终止路径均进入。被跳过的节点要有具体原因 | 发布最终结论、余量、唯一后续建议并释放本轮资源。已 FINAL 则仅补未发布内容并退出 |

**控制器语义。** 单主控持有独占锁。并行进程只更新自己的持久任务记录，以原子写提交。主控以入参、阶段和父任务构成稳定任务 ID，保存 pending/running/done/retry/blocked/skipped、PID 或作业号、租约、attempt、退出原因和产物位置。计算完成与已发布分开登记。整批冻结及发布节点须成功推送才放行其依赖。批内每场独立使用已原子锁定的父记录。网络中断先补推，不能重算已完成结果。每次任务退出、重试结束或发布后重算可运行集合。若有活动任务，持续监控并补位。只有 FINAL 或确实无可执行工作且存在无法排除的阻塞才退出。

## 3　复用路径与模拟实现

- 保留当前已授权的私有环境及资源，沿用 `P Y WE_MODEL NAVSAFE_ROOT NAVSAFE_PYTHON NAVSAFE_DATA_ROOT NRE_BIN` 等真实配置。将原 Student Value 目录显式映射为只读 `SV_OLD_O`。另设持久 `G_WORK`，隔离旧 O、R、CODE、SV、OUT。所有原始记录和模型仅存服务器。不要继承过期的资源许可、通知或控制器。详见[私有映射](../student_value/RUNTIME.md)、[E 执行手册](../transferability/RUNBOOK.md)和[F 执行手册](../execution_error/RUNBOOK.md)。
- 从 `P/rcsd/rc102_long_1221/train/u10000/policy.json` 的 snapshot 恢复 π。N 用 `SV_OLD_O/training/S2_1222251_N/3000.pt`、`SV_OLD_O/training/S2_1222252_N/3000.pt` 和同目录的原分区，或原发布索引指向的同一物理资产。检查实验角色时禁止拿同名异初始化头代用。
- `Y/reports/root/rows.json` 的排序键恢复 case。按 `Y/study/main/library.json` 中 groups[token][candidate]、samples[owner].decisions、tune.json、`Y/training/nearest/design.json` 对齐时钟。首段优先读 `Y/bank/root/grid/<token>/<f>/<program>/<token>/plan_records.json`。生成匿名锚点可以从仓库根运行 `python research/closed_loop_correction/design.py --anchors` 并重定向到 G_WORK。新分支必须用新 owner。旧 S2 的实际 N 分配优先，不另求最近分支。
- 去重键至少含父头与角色、case、来源、场景初态、真实因果前缀、绝对帧、专家身份与区间、学生调用计划、控制器和观测预处理、随机流切换点、终止与评分口径。先查已有等价完整回合，其次前缀/原生计划、完整条件 KV/去噪特征、原图，最后才补必要前向和复演。多个逻辑任务共享物理结果时记 alias。F 的半秒响应、E 的教师续程、P7 的学生前缀不能当学生持续驾驶。旧训练裁剪 KV 不代替原生完整条件，改变状态后只允许复用分叉前的历史。
- 仿真参考[前缀分叉](../compatibility/p789/results/scripts/trunk.py)、[专家调度](../../rc102/teacher/plugin/rc102_tree.py)、[原生服务](../student_value/scripts/native.py)、[观测记录](../student_value/scripts/edge_adapter.py)。旧 trunk 有顶层任务与关渲染逻辑，只移植纯函数。仅在无 CUDA 上下文且单线程的 CPU 状态允许安全复制，否则从根独立恢复。同步更新背景车内部状态、控制器、导航和相机历史，尤其是专家驾驶期间学生下一次推理所需的历史。只有确定后续无需该帧时才关闭渲染。v 不能直接读取 d 分叉后的计划或传感器。
- 观测特征、训练与分析分别参考 [features](../student_value/scripts/features.py)、[cache](../student_value/scripts/cache.py)、[prepare](../student_value/scripts/prepare.py)、[train](../student_value/scripts/train.py)、[paired](../student_value/paired.py)。严禁直接启动旧脚本的运行、历史写入、散列和通知逻辑。只引入本轮需要的纯计算。
- GPU、CPU、DDP 端口、渲染通道统一租约，按实有资源调度。每 500 步和终点原子保存双 rank 主参数、发布参数、优化器、随机状态、模型模式和游标。只从同一作业最近共同提交步恢复。故障只重试无效任务，保留所有尝试。遇到相同技术错误连续三次，停止盲重试，定位并尝试其他可用恢复路径。发现实现错误时隔离污染范围、保存证据、修复并只重跑失效任务，不能改设计或以技术问题为理由换科学路线。

## 4　预算是上限

| 计算 | 最大新增逻辑量，实际按条件扣减 |
|---|---|
| G1 发现 | 46×4=184 条交还分支。旧无助、完整 N 直接引用。缺少重建所必需的信息才补每场一次根或 N 名义恢复，分别计费 |
| G2 发现 | 至多 46×4=184 个第二段格。每个 Q 格最多补删首、YY、连续 XZ、连续 XX 四个，至多 736 个。删次、XX 与既有结果复用，相同连续控制或重复窗口的物理任务只运行一次 |
| v | S 每场至多 4 个，R 每场至多 9 个。S、R 不相交，合计不超过 414 个。空组不运行 |
| B 局部分叉 | 仅 R 过门后，最多 46×3=138 个 5 tick，标注后不做完整续程搜索 |
| G3 | 遵从 [唯一派发表](LEARNING.md)。最多新增 6 头、18,000 有效更新、2,240 个同批自主回合，不另外复测 |

前缀恢复、补渲染、别名、实际新增有效工作和技术重做分别列账，不能把最松上界当成应完成数量。只有 G3 终点计入自主评测。G1/G2 的仿真工作不得抵扣自主样本。

## 5　最小证据及发布

下列文件相对私有 `G_WORK`。格式可用 CSV/JSONL，保留原始精度。每条可追溯到任务、来源和物理输入。

| 私有记录 | 必含内容 |
|---|---|
| inventory、lock0、cost | case/drive、K/U/M、N owner、X/Y、入口时长、可用路径、命中层级、别名、缺失原因、资源占用与新增量 |
| interventions、ticks | 流、角色、父轨迹、t/k/r/g/e、请求与实际演员区间、每次交还后学生周期数、状态来源、控制、噪声键、DS、官方/到达/接触/责任/舒适/终止、回退与技术状态 |
| lock1、validation、gates | 覆盖分母、排除首因、全部备选和未运行原因、固定代表、删段和同人/连续对照、S/R/W/I、v 配对及每条判据的数值/阈值/布尔值 |
| labels、contract、train | 每个新标签的真实观测、actor、控制与有效长度、独特数、B 时间偏移、T 与 R_B、逐步双 rank 槽流、分区、恢复点、成本和端点 |
| episodes、effects | case、drive、arm、order、物理头、块内位置、step、mode、eval_seed、action_offset、DS/score、success、goal、contacts、strict、fault、termination、status、fallback、attempt。附所有对比的每顺序值、区间、删除范围和分解 |

公开范围仅本目录的实现、测试、无敏感信息的聚合表、报告和台账摘要。每个发布点更新 `results/progress.md` 和机器可读 `results/status.json`，列出已完成/运行/待做/跳过的节点、预算、当前判据和下一步。提交 `LOCK0.md`、`LOCK1.md`、`G1/REPORT.md`、`G2/REPORT.md`、`GATES.json`、按需 `READY.md`、`TRAIN.md`、`G3/REPORT.md`、`FINAL.md` 和 `FINAL.json`。未测单列原因。每组分别写出假设、实际干预、对照、有效分母、正反证据、判定、限制和放行节点。FINAL 的首段直接回答何时介入、是否真要换专家、学生从恢复监督学到了什么。

仅显式暂存本轮文件，正常提交并 `git push origin main`。并发更新先安全同步，禁止强推、覆盖他人改动或上传路径、逐场身份、场景资产、原始传感器、模型、缓存、密钥。发布失败保留待推状态并继续独立任务。真实阻塞时发布 `results/BLOCKED.md` 说明影响、尝试及恢复命令，若网络受阻先本地留存。下次恢复仍运行同一个 `python scripts/run.py --resume`。
