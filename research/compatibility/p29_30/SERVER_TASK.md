> **已暂停，勿执行。** 本页仅保留原始设计。停止派发 P29、P30 及其关联任务，保留已完成进度与缓存。当前唯一执行入口为[全量示范选择实验](../../full_selection/SERVER_TASK.md)。

# P29–P30 服务器执行单

仓库 IDayday/alpamayo-2-Edge---RL，目标分支 main。**仅实现、实际运行、导出和提交。** 本页与 [plan.py](plan.py) 产生的固定表是执行范围。研究侧保留解释与选择权。不要运行 observations.py、历史分析脚本或研究侧规则，不计算胜负、改善、均值、排名、预测、分支选择或研究判据，不写结果解读，不用成绩做任何调度决策。不核验哈希，不做文件校验，不生成校验清单，不跑额外预检、复验、补种子或旧工作流。允许按进度记录续跑，保留技术异常和模拟器原生输出。不要调用外部通知。

## 1　同步、资源和入口

1. 在现有仓库保留未提交修改与运行服务，将本地 main 快进同步到 origin/main。必要时使用独立工作区。只在 research/compatibility/p29_30/results 下写入本次实现与原始输出。保留计划、历史结果、权重和老缓存。
2. 继承 P28 的服务器设备授权、环境、服务地址配置、进程锁、并发上限、STOP/PAUSE 和资源管理。沿用 Y、P、H、OLD、OLD456 至 OLD2526、WE_MODEL、EMBED_CACHE、LOCAL、FEATURES、OFF、NAVSAFE_DATA_ROOT 等私有配置。将 P28 的 O 保留为 OLD2728。为本轮的 O 另选一个持久工作目录，重启继续用它。不要让历史 env 再覆盖当前 O、OUT、CODE、PLAN。不要提交私有路径、环境、令牌、原始场景标识或图像。
3. 在 results/scripts 适配 [P28 代码](../p27_28/results/scripts/)，包括 jobs、cache、prepare、train、frozen、原生客户端、dispatch、调度、导出与 run.sh。按新表接入 P29、Fit、P30、Risk、Reset、Interface、dense、fm4，不要启动旧队列。在仓库根目录完成脚本和私有配置后实际运行，不能只提交入口。

```bash
export R="$PWD"
export PLAN="$R/research/compatibility/p29_30"
export OUT="$PLAN/results"
export PYTHONPATH="$R${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$O/plan" "$OUT/scripts"
python3 "$PLAN/plan.py" "$O/plan"
bash "$OUT/scripts/run.sh" all
```

4. 首次执行用 [plan.py](plan.py) 生成全部表。重启复用同一份计划。P29、Fit、旧头的 Interface 与原生任务可独立调度。每块 P29 先跑 S，再按 position 交接。P30/Risk/Reset 各块等头就绪按 position 同一 lane 连续执行，块间并行。P30 不读取 P29 结果。各 Fit 完成后依赖项立即可调度，调度循环持续释放就绪任务。一个头阻塞时该块其余可用头也要跑。不得依据驾驶成绩重试或提前停。
5. 复用本轮已提交进度，按 job、run、step、rank、task、perturbation id 恢复。只在技术异常时修复并续缺项。旧状态缺失时先从原作业已有备份恢复。确实无法启动时对该项及直接依赖标 blocked，保留脱敏错误和恢复命令，继续独立任务。禁止静默换模型、换输入、用默认专家、跳过前缀或以占位成功代替。没有可执行项后正常收尾，不空等。

## 2　固定任务表

| 表 | 调度要求 |
|---|---|
| [heads](design/heads.csv)、[train](design/train.csv) | 8 个旧头，12 个新头。12×160 = 1,920 次新更新，无 Prefix、RC102 重训或新双路径 |
| panel.csv、[axes](design/axes.csv)、retain.csv、keep.csv | 原四位置顺序不变，载入四个额外 A 库分支，K 池沿用，48 个保留观测用于 FM4 |
| episodes.csv | P29 16 个 S 和 96 个干预分配，P30 160、Risk 40、Reset 20。共 332 个逻辑分配。自然提前终止不补 |
| interface.csv、perturbations.csv | 320 个静态任务，32 条旧输出直接复用，288 条按新表取原生输出。只对 64 个 Start 任务各做 15 个局部前向 |
| dense.csv、fm4.csv | 各 12 个新增头。dense 每头六条分支十相位，FM4 沿用 keep 输入与四个种子，旧头不重跑 |

## 3　P29 原生前缀与交还

- 沿用 [native.py](../p27_28/results/scripts/native.py)、[predict456.py](../p27_28/results/scripts/predict456.py) 和 [edge_adapter.py](../p27_28/results/scripts/edge_adapter.py)。全程保留 NavSafe 原生交通、渲染与 LQR，10 Hz、0 和 5 帧预热、8 帧首控、以后每 5 帧重新规划。原生 Edge 单轨、十步去噪、文本及通用种子为绝对帧，动作种子为绝对帧加 action_offset。用 [slots.py](slots.py) 的 sampling_seeds 和 actor_for_query。P29 的程序切换只看 cut、expert_ticks、return_at，不能复用 P27 的换噪声或换头逻辑。
- S 用表内第 100 步 Start 全程自主，保留每次真实计划、计划时间参数、自车及相机历史、接管前状态。其余任务从 prefix_job 取同块 S 在 cut 前的前缀。若支持包含环境、车辆、半反应交通、控制器、视觉队列和 RNG 的完整快照，用 cut 查询前状态逐臂独立恢复。否则从帧 0 用该 S 在 cut 前的每次计划逐步推进原仿真，仍采集真实连续相机与自车历史。注明 snapshot 或 replay。复用原计划时遵循旧坐标变换，queries.plan 到 selected_ego 仅交换一次两列。禁止复制未来状态或使用 S 在 cut 及以后的计划。S 在 cut 前已经自然终止时，按共同前缀记六行 not_reached 并引用原始终止，不能造六个独立物理回合。
- 通过 [P456 分支映射](../p456/slots.py) 和 Y/study/main/library.json 的 book['samples'][book['groups'][ts[case]][index]] 取 expert_branch 的原 owner、入口、时序和程序，必要时由对应的 Y/bank/root/grid 原程序配置解析。左右列 L、R 仅表示两个分支，不代表专家名。借用 [trunk.py](../p789/results/scripts/trunk.py) 的在线专家接口和 treepolicy 原调度。要支持实际分支中的 P、L、R、DriveRL D=2400 和 S=3800 及程序接力。不要照搬其中仅装载 3800 的设置、P8 固定帧、关闭渲染、相机空函数或历史选择器。每个分支有独立专家状态并用连续的场景历史初始化。
- 在 cut 查询前把控制权交给指定程序，从当前实况生成计划。程序内部相对时钟从 cut 算。例如 D25 为前 25 tick 用 D 然后 P，PS 为 P 15 tick、S 40 tick 再 P。沿用原专家的轨迹格式、跟踪方式、时间参数和正常切换逻辑。专家驾驶中同步维护学生所需的真实视觉、自车和导航历史。禁止将示范里的动作序列原样打到新状态，禁止使用替代标签或提前取未来观测。
- expert_ticks 为 5 或 15 时，在 return_at 查询之前切回同一个 Start，立即在实际历史上重新运行原生策略。到时优先交还，禁止在该帧继续专家内部切换。expert_ticks 为 −1 时跑完整程序至自然终止。保持控制器转角、车辆、交通与绝对时钟，不重置车辆或用旧学生预测续接。若回合在切换前结束，保留真实终止及未发生的切换字段。非零 fallback 原样保存。
- 每次查询输出实际 actor、原程序标识、相对 tick、头、采样种子、计划、时间解释、切点和返回事件。每拍输出车辆和控制器前后状态、实际执行者、命令、接触和责任。保留实际首个专家帧、首次交还查询帧、交还后实际执行的学生 tick 数、前缀来源、共享或未到达原因。切换两侧保留相机历史的匿名帧号和时间，不上传画面。只记录运行事实，不求最佳程序。

## 4　P30 共用断点与抽样

1. jobs 的 checkpoint、ready、blocked、initial_root 加 OLD2728 映射。按 heads 表的 run 和 step 找 OLD2728/train/<run>/<step>.pt。Start 是 p28_组_顺序_Start 的 100.pt，B00 是 p28_组_顺序_Single 的 260.pt。二者直接用于新偏移原生评测。新臂 B10、B01、B11 各自从对应 Start 的 100.pt 及 state_100_rank0.pt、state_100_rank1.pt 恢复，不得从 B00 续训。
2. 准备训练槽时调用以下代码。直接用 P28 入库的 Single 槽位记录。保留原 K 行、原 prefix 行、未换位置以及每个 repair 的采样分位。替换后用新 branch 自身的 repair 概率逆采样、原历史和 tune 权重。行主键始终包含分支，特征可共享，同一个输入的两个标签不能互相覆盖。只重建缺失的特定训练输入，不重做 A 库。禁止读取自主回合、Interface 或 FM4 作为训练数据。

```python
from research.compatibility.p29_30.slots import materialize
seq = materialize(job, book, ts, learn.entries,
                  R / "research/compatibility/p27_28/results/Fit/slots.csv.gz")
```

3. 用本次 seq 产生 schedule、actual sample、额外元数据。删除 P28 的双路径准备、伪造 1–260 全时钟抽样、Prefix 依赖和 Coin 分配。按同组同顺序同 rank 复用原 pad_length，额外分支更长则同组新臂统一扩至所需长度，记录实际值。每步 8 槽，5 个场景槽、3 个 K 槽，各 rank 4 槽。每个新 run 共 1,280 槽，每场 200 个含前序保留，K 为 480 个。
4. 复用 [train.py](../p27_28/results/scripts/train.py) 的 Master、restore、snapshot 和 [cache.py](../p27_28/results/scripts/cache.py) 的原始单路径 splitloss_parts。恢复 FP32 master、已发布权重、AdamW、RNG、状态与时钟。冻结 VLM 和动作网络前 23 层，训练范围不变。仅 k=101…260，沿用 3,000 步学习率时钟、lr_scale=1、seed+1009*k+1000003*rank、denoising_ids(4,k)、全局梯度裁剪 1、cap=0。repair 用 C+0.065(D+V)+0.15I，前序和 K 用 C+0.55V+0.45D+0.05P。每 rank 四槽均值，梯度汇总乘 0.5 后裁剪。每十步可恢复，保留 260 步发布权重与完整 rank 状态。技术重启从最近本轮断点续跑。
5. P30、Risk、Reset 均独立原生全程驾驶，不接专家、不换头。按表给定新偏移运行。Reset 单独记录，不覆盖第一次。dense 按表内六条分支读取训练缓存的原始路径，不只读实际选中的四条。FM4 用旧 H/inputs 和 62001–62004，保持旧输入、原生动作与控制导出。不能重启历史主流程。

## 5　Interface 只做指定前向

- 用 [frozen.py](../p27_28/results/scripts/frozen.py) 和 [probe.py](../p27_28/results/scripts/probe.py) 的完整条件前向。输入为表内 row 对应的 A 库原始传感器历史。复用 OLD2728/conditions/<branch>/condition.pt 对应的原首帧和已有特征。其他行共享源输入，确需完整条件时经原 Y/features/<name>.json 的 p 和 Frozen.condition 重建一次，必须保留完整三维姿态，换头前保持条件固定。不得拿最后五层缓存模拟全层。若指定时点没有原始行，单独记录 blocked，不能用邻帧替代。
- source=P28Probe 的输出从 [旧 Probe](../p27_28/results/Probe/) 按 branch、head、frame、action_offset 读取 native、xy 和命令。新行依次固定条件、装入指定头跑十步，保留原生动作、轨迹、命令、目标、掩码和 α。可复用完全相同的源输入、头和采样种子对应的前向，各自仍用本行的控制上下文。只记录既有探针字段，不做横向统计。
- sweep=1 时，对表中每个扰动分别用 slots.intervention(native,row) 作用于同一份原生动作的副本，按原 action_space.action_to_traj 和本行 history_xyz、history_rot 重积分，用该行 ctx 和 tracker.lqr 输出五拍命令与速度。保留归一化动作、轨迹和命令原值、perturbation id。零扰动可引用原输出。禁止更改上下文、反传、选择最优动作或将扰动送入模拟器。sweep=0 不做扰动。

## 6　归档与提交

- 按上轮格式提交 results/scripts、脱敏实际任务表、status.csv、恢复记录与运行资源，分目录保存 P29、P30、Risk、Reset 的 episodes.csv、dispatch、queries、events、ticks。保存官方 success、goal、终止原因和帧、contacts、attributed、comfort、DS、route、原始种子和 fallback。逻辑行、引用前缀与实际仿真次数分别记录。保留早停、失败与不可评分的原始记录。
- 提交 Fit 的初始化来源、槽、实际步、损失分量、梯度与学习率、断点索引、逐行 dense 和 FM4，Interface 的原始前向及扰动行。大日志按上轮分片压缩。只交匿名结果，不上传权重、优化器、大特征、原始图像、完整 KV、私有配置或路径。
- 分实现、已完成原始结果、最终状态分批提交并 push origin main。只暂存本轮 results 变更，不强推。最终只回报提交链接、实际完成任务数、优化更新数、仿真数、技术阻塞及恢复入口。不写分析、建议或下一轮计划。
