# 服务器 Codex 持续执行单

仓库 IDayday/alpamayo-2-Edge---RL，main。工作限定在 `research/joint_feedback/` 和独立服务器私有目录。先读 [总览](README.md)、[H1](H1.md)、[H2–H3](DESIGN.md)、[判定表](DECISION.md) 和本页。自行实现、运行、分析、裁决、提交、监视和恢复，直到 FINAL 或真实不可恢复的依赖阻塞。不得中途只交计划、只投递任务或等待阶段确认。本轮不恢复 G、P29–P30 或更早队列，不核验哈希、校验和、文件完整性，不发外部通知，不运行独立道路、外域、部署或新课题。动作时钟、角色、同一历史、负例、暴露与配对分母属于科学检查，必须执行。

## 1　启动

在仓库根目录，保留其他改动和任务，安全快进。确认没有同一私有目录的在运行主控。

```bash
git pull --ff-only origin main
python research/joint_feedback/rules.py
python -m unittest discover -s research/joint_feedback -p 'test_rules.py' -v
```

本提交含方案、纯规则和测试。它没有执行训练。服务器首次运行时在本目录实现 `flow.py`、`scripts/run.py`、旧记录导出、干预与训练适配器、统计和发布逻辑，并马上执行。已有实现则恢复原台账。下列是应实现的入口约定。

```bash
cd research/joint_feedback
python flow.py next
python scripts/run.py --resume
```

只读 next 输出当前允许的节点、活跃任务和阻塞。主控 --resume 持独占锁。先做最小调度器和三个 H1 worker，运行 H1 时可并行做代码适配和合成数据单元测试，不启动正式计算。实测前覆盖早停、教师内部换人、原生相机历史、绝对帧噪声、别名、风险反向、缺一个端点拒绝判定、恢复后不重复、角色时钟和重采槽位。禁止为调代码另开正式场景。

## 2　依赖顺序

| 节点 | 前置、可并行与完成条件 |
|---|---|
| INVENTORY → H1a / H1b / H1c | 建只读映射和持久台账后同时执行三项旧分析。此时模型服务器、仿真、训练全关。私有结果与已公开汇总交叉核对，差异追溯，不填补臆测值 |
| H1_DONE | 三报告和缺失说明发布后才能进入后续实验。可选资料确实未记录，单项记不可识别、写清最强仍可回答的子问题。涉及后续处理名单的关键缺口须先解决 |
| NS_LOCK | 先锁定 NS 逐槽映射、S、ΔS、别名、两序训练合同，再锁 H3 的 A、两窗/标签日程、处理优先级、噪声、所有可能端点及旋转位置。提交聚合摘要。不得用 H1 观测效果变更规则 |
| NS_TRAIN ∥ H3_d | NS_LOCK 发布后启动两个 NS 头，可与 H3 新反馈数据生成并行。d 场间并行，同场按优先窗先后。命中已有完整语义就引用。冻结前不能启动验证流 |
| D_LOCK → H3_v | d 全结束，固定 T、剔除原因、物理来源、时钟、反馈与名义标签对、v 任务。先发布再看 v。发现覆盖不足直接记录 v 未测。v 场间配对并行，其他资源可准备标签接口。NS 训练仍可继续 |
| H3_GATE | 汇总覆盖、确认和缺失。按 rules.route 唯一选路，登记未测节点。技术异常不得走备用。主路线通过后只建 J/P，未通过且符合条件仅建 JS/PS |
| JOINT_READY → JOINT_TRAIN | H3_GATE 已发布且 NS 有两个真实冻结终点后才放行联合训练。锁 T、配对标签、逐槽相同位置、至少一次保留、覆盖率与所有模型来源，发布后开训练。不同臂和顺序可以同时训练。纯压缩时跳过 |
| TRAIN_DONE → EVAL | 确认所有获准端点可用并推送摘要后才开始一次同批全量自主评测。块内轮换串行、块间并行，计划未授权的路线不得抢跑。无获准联合臂时仍要评 N/C/NS |
| H2_DECIDE → H3_DECIDE → FINAL | 终点完整后先出压缩与入口效应，再出联合检验与安全分解。按 [裁决表](DECISION.md)给唯一建议并提交，释放本轮进程。未获准项目逐一注明未测，不得把上限当完成目标 |

NS 与 H3 的反馈采集没有统计依赖，NS 训练先行，合并评测确保主对照同批。若技术阻塞，完成不依赖该项的工作，公开已完成和未完成节点；不能私自删臂、拆批、用旧端点分数强行结题。

## 3　服务器数据和接口

沿用已授权的 `P Y WE_MODEL NAVSAFE_ROOT NAVSAFE_PYTHON NAVSAFE_DATA_ROOT NRE_BIN` 等实际环境。显式设置只读 `G_OLD` 指向 G 原 G_WORK、`SV_OLD_O` 指向原 S2 工作区，新建持久 `H_WORK`。只读目录与 H 输出互不嵌套。不要把 G 的 FINAL、锁表、任务 ID 或端口沿用到 H。切勿直接启动或导入有副作用的旧入口；特别是 [common.py](../closed_loop_correction/scripts/common.py) 会自动加载 G 的私有环境并写回旧目录。只移植纯函数与已验证的数值逻辑。

| 依赖 | 只读路径与注意事项 |
|---|---|
| 三项旧分析 | `G_OLD/inventory/anchors.json`、`frozen/{discovery,validation_plan,nominal_offsets,learning_route}.json`、`cases/`、`tasks/`、`validation/tasks.json`、`evaluation/episodes.json` 和各有效 attempt 的原始指标、ticks、expert_inputs。若目录迁移，按登记的同一次运行关系恢复。公开聚合数不能替代逐场训练映射 |
| 头登记 | π 由 `P/rcsd/rc102_long_1221/train/u10000/policy.json` 的 snapshot 读取。N 用 `SV_OLD_O/training/S2_<order>_N/3000.pt`，C 用 `G_OLD/training/C_<order>/3000.pt`。NS 和其他 H 头只从 H_WORK 读取。各头可使用原发布索引指向的同一物理镜像。不得静默换用同名近似头或重训 A/N/C |
| 训练分区与特征 | S2 N 和 G C 终点目录内的 `partition0.json`、`partition1.json`，G 的 `labels/materialized.json`、`features/`，A 的 `Y/study/main/library.json`、`tune.json`、`Y/features/`、`Y/training/nearest/design.json`。按真实 owner、token、决策、角色及 step/rank/position 对齐，不凭文件名推断同一性 |
| 仿真与标签 | `Y/reports/root/rows.json` 排序键、`Y/bank/root/orig/<token>/plan_records.json`、`Y/bank/root/grid/<token>/<f>/<program>/<token>/plan_records.json` 与 leaf 记录。参考 [锚点](../closed_loop_correction/scripts/index.py)、[原生适配](../closed_loop_correction/scripts/edge_adapter.py)、[动作流](../closed_loop_correction/scripts/resident.py)、[监督](../closed_loop_correction/scripts/supervision.py)、[特征](../closed_loop_correction/scripts/feature_worker.py) |
| 训练和统计 | 参考 [训练分区](../closed_loop_correction/scripts/contract.py)、[数值定义](../closed_loop_correction/scripts/math_runtime.py)、[训练](../closed_loop_correction/scripts/train.py)、[原生评测](../closed_loop_correction/scripts/evaluate.py)和[统计](../student_value/paired.py)。G 的路径、模型名与 C/D 条件分支不能原样继承。H 由 rules.py 与本轮协议裁决 |

**缓存复用顺序。** 先找完全同义的完整闭环结果，其次用同一前缀及原生计划、完整条件 KV/去噪缓存、原始图像，最后只补必要的新历史或缺少的冻结前向。键含数据角色、父头、场景和因果历史、绝对帧、演员日程、控制器、渲染与预处理、动作流及切换点、评分与终止口径。只有前缀相同才能共享前缀。名义同帧不能复用偏离后的视觉。已存在有效历史但缺保存观测，先从同一次的原输入重建，仅在主门已过且无法恢复时允许精确重放同一获选 d 前缀至所需最后标签，不重新打分或换候选，无法重建时阻塞。

**三个易错点。**

1. G 的 worker 按单个 actor 段检查中间学生周期。H 必须按真实接管区间计数，第二段内部换人仍是一段。专家阶段也要同步更新学生相机、姿态、导航、控制器与交通历史。按绝对决策帧对齐学生随机流，保持文本随机源。每对 O/F 在 g 之前的状态、观测和学生计划必须同源，之后各自重规划。进入 F 前若 O 已碰撞，不得假装能从同一状态安全介入。
2. G 的 ctx[21:31] 为五对命令，ctx[31:36] 为有效掩码，ctx[36:41] 为目标速度，使用原字段语义。先确认 pre/post 对齐及单位。新历史按原 tracker 构造速度、命令、控制器记忆和五个有效 tick。使用实际专家 actor 的控制，不把失败、学生或未执行的长未来标正。只用在新状态生成的特征。不得将 jactrl 的采样权重再乘到重复位置。
3. G 的 resident 只认识部分旧头，H 用显式注册表按物理头和顺序装载，切回 π 也必须确认实际激活头。模型驻留可以共用，不能让前一臂的缓存、控制器、时钟或随机状态跨回合泄漏。若不同头按同一名称加载，停止该批、修复受影响终点，禁用结果择优。

## 4　资源、恢复与限额

- 私有任务记录按 (study,batch,phase,order,case,arm,history,clock,stream) 等语义键幂等派发。同义任务保留逻辑映射。单主控原子更新状态；worker 只写各自私有结果。记录运行/等待/重试/别名/跳过/阻塞/已完成未发布/已发布、作业和租约。GPU、CPU、端口、渲染通道统一租约，优先填满已授权资源，每个训练任务两个 rank。按实际可用显存调度，不能干扰他人任务。
- 每 500 步及终点原子保存双 rank 参数、主参数、优化器、模式、随机状态与采样游标。中断仅恢复同臂同顺序最近共同提交步。低分、碰撞或超时驾驶均为正式结果。仅运行故障、回退、不可评分和语义错误可修复后补跑受影响任务，保留全部 attempts。连续三次相同技术失败先诊断，尝试合适替代路径，不盲重投。
- H1 零新增计算回合。H2 只新增两头。H3 以第一段失败的实际场景为限，最多 33×2=66 个 d 二次介入回合，v 最多 33×2=66 个配对回合（33 对），命中缓存和早停扣减。需要精确补观测时每个 T 至多一次获选前缀重建，最多 33 次，另计，不产生有效端点。每场最多三个新训练决策、最多 99 份反馈特征；已有同义资产优先。不得为 H1 补拍。正式训练和自主上限分别是 6 头、18,000 步、2,800 回合。无追加验证、扫参或选择性复评。
- 每个发布节点先登记并推送摘要，再放行依赖。主控持续监控、补位、断线重连；活动任务未完时不得报告 FINAL。提交失败先重推未发布结果，不重复跑计算。真实阻塞写 `results/BLOCKED.md`，说明缺口、尝试、影响、剩余预算和恢复命令。不将技术缺口当科学否定。已结题再启动只补发布。

## 5　记录与 GitHub 交付

私有 H_WORK 保存每条分叉、旧来源、任务对应、曝光、观测、训练日志和逐场端点。每条端点含 case、drive、arm、order、head、step、mode、batch、position、seed、action_offset、DS、score、success、strict、goal、contacts、fault、termination、comfort、progress（可用时）、status、fallback 与 attempt。统计保留全精度。

所有判断均使用原始精度，聚合足以复核分子分母。每个发布节点更新 `results/status.json`、`results/progress.md`，只提交本轮实现、测试、汇总及下列文件。先发布锁定信息，再产生下游结果。用正常 git commit 和 `git push origin main`，精确暂存本轮文件，遇并发更新先安全同步，禁止强推。禁止上传私有路径、token、逐场身份、传感器、模型、缓存和连接信息。

| 交付 | 最少内容 |
|---|---|
| H1/{a,b,c}/REPORT.md 与汇总表 | 成败转移、时机时长交叉、实际专家对机会、状态与控制差异、分母及未测原因。发布 H1_DONE |
| NS_LOCK.md、D_LOCK.md、H3_GATE.json | 原 N 真实独特数、NS/C 差异和别名、各窗结构机会、实际干预和复现漏斗、分组分母、每个条件的数值/阈值/通过与否 |
| READY.md、TRAIN.md、exposure.json | 实际选路、各臂来源、两序位置与支持、有效混合比例、同钟配对、训练和预算、旧权重复用 |
| H2/REPORT.md、H3/REPORT.md | 全部已测对照、局部/全量、反向、逐组贡献、成败翻转与风险。未放行时写明未测，不留空 |
| effects.json、drive_totals.csv | 对每个比较、面板、顺序、匿名 drive 分组发布 n、配对 DS 差值和、成功/严格/责任/丢失变化。用本轮一致的匿名来源序号保留排序，可据此复算整组 bootstrap 和删除范围，不上传逐场轨迹 |
| FINAL.md、FINAL.json | 分别回答完整性、反馈独立增量、自主应用、安全保持。列已证实、未决、未测和唯一下一方向，附实际成本、有效次数、复用、技术重做和未花预算 |

结束时释放本轮资源，明确后续仅为建议。
