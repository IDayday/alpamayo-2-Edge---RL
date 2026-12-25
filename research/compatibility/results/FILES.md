# P1–P3 原始记录接口

本目录仅存执行工件。任务定义见[实验单](../README.md)。运行基线为 347032ac5c0aa21cdded26c5cb17357bb7b81d14。历史资产基线为 5dd51b6e9ae91832673b73f0828897be282c8430。

## 只读校验

从仓库根目录执行。使用 Python 3.11+ 和 NumPy，关闭优化模式。校验程序不调用 GPU、仿真器或训练器。

```bash
set -eu
unset PYTHONOPTIMIZE
p=research/compatibility/results
python3 -m unittest discover -s research/compatibility -v
PYTHONPATH=. python3 "$p/scripts/verify.py" "$p"
(cd "$p" && sha256sum -c SHA256SUMS)
```

## 索引与存储

- 全局键按 plan/teachers.csv 的 case、idx、teacher_sha 连接。修正分支用 cNNN-idx，保留分支用 cNNN。row 在分支后追加 @决策帧，时间分辨率 0.1 s。所有 SHA 均为 SHA256。空值表示无对应记录或字段不适用。时间戳按 UTC Unix 秒计，训练耗时按进程经过秒计，显存单位为字节或列名注明的 MiB。
- plan 和 locked 是生成器的原始输出。P1/root.csv 严格按 edges 的键记录三条分支的平方范数与两个内积。audit/freeze.sha 固定原始清单、冻结清单、梯度表及当时的 Gram 代码。audit/code.csv 把执行版本映射到整理过排版的发布版本。源代码锁以执行版本为准。新运行另建锁。
- audit/assets.json 登记历史库、头、训练器、执行环境和日程。features.csv 与 background_features.csv 以 row 连接本机缓存和本次补核验的背景缓存。feature 是模型输入文件摘要，rgb 为相机数据摘要，rgb_file 标明是否另行核验了原图文件。targets.jsonl 按实际引用行记录概率、已除以原抽样概率的权重、去噪状态摘要和原始监督。seed 是历史生成时的帧种子。每个特征只使用其唯一的父去噪路径，K=1。四个分位和四个去噪位置均不构成独立噪声。未补生成多噪声缓存。
- P1/proxy.csv 的 index 指向原 Q192 的 keys，offset 和 n 指向原代理及 tune 的连续行。L/J 为原分配成员标识。local.npz 为锁定分支的局部矩阵、保留矩阵及原始系数。substitutions.csv 只匹配 A 库、同场、同入口、同程序及决策 tick，n 为缓存匹配数。无匹配时保留空值。
- P1/measurements.jsonl 的 mode 连接同名 NPZ 文件。branch 确定矩阵行列，gradient_sha 是私有完整 FP32 梯度 NPY 文件摘要。total 为分层 Gram 之和，分层按 layers.json 的左闭右开参数区间组织。FP32 分块乘积用 FP64 汇总。主测量采用后缀四分位、相位 1、4、7、10。replicate 为同靶独立反传。before 单独测量最近前序保留帧。entry 用入口，suffix 用四分位。分时测量在原十次 Euler 路径上按剩余噪声尺度 1−i/10 分段，high、mid、low 的索引为 0–3、4–6、7–9。每段独立构造损失反传。
- P1/entry.csv 和 paired_entry.csv 记录入口身份和逐字段一致性。control 包含初始转角和跟踪损失用到的五拍车辆状态，含后续状态。entry_current.csv 分开登记当前状态、完整控制器上下文、隐藏特征、有效拍上的目标差异。changed_valid_ticks 为从零起算的有效拍索引。
- 控制命令按五拍排列，每拍为归一化右转向、归一化纵向控制。速度为 m/s。valid 为有效拍。C、D、V、I、P 依次是跟踪损失、动作均方偏移、速度场均方偏移、反向速度惩罚、路径距离。cmd 和 speed 为缓存端点经控制器得到的命令与速度，target 及 target_speed 为对应原监督字段。测量值按样本保留。
- P2/background.csv 保存原日程的前 200 个全局批次。第 101 批以 inject.csv 完整替换。P2/prelock.json 绑定共同状态、分叉前读数与拟更新。warm_gram.npz 为预热头的探针梯度内积。planned.jsonl 的 grad_delta 每行按 probe 顺序保存探针梯度与裁剪后梯度、FP32 拟更新量的两个点积。拟更新只读 AdamW 状态计算，未调用优化器更新。warm 的两个 state 文件保留在服务器，含主参数、优化器、各随机流及游标。共同状态使用 warm 的两个分片及固定学习率函数恢复。
- P3/slots.csv 记录每次曝光、激活位、抽样哈希和行身份。prefix.csv 记录两侧前序帧可用性。audit/partitions.csv 为每个 run 的双分片摘要。各步先按 rank 再按 slot 排列，active=0 的槽照常前向，始终全局除 8。
- P2、P3 的 checkpoints.csv 连接各自 runs 子目录。artifacts.csv 记录未压缩原件摘要。steps.jsonl.gz 的 step 为相对更新步，k 为日程步，rate 为学习率，gnorm 为未裁剪全局范数，clip 为裁剪系数，update 为主参数实际增量范数。slots 每行按 loss、C、D、V、I、P、active 排列。probes.jsonl.gz 按 run、step、row 连接 audit/probes.csv。P2 的零步由 warm 第 100 步共享，shared_zero.json 只做键映射。每次分叉单独恢复，B_repeat 独立执行。P3 零步使用原始 root。
- P3/episodes.csv 用 job 对应 locked/eval.csv 从 1 开始的行号，run_id 为独立执行标识。updates 为头在各自日程的版本号。DS 与 route 是原生分与百分比，success 为官方字段，goal 表示 goal_reached。inputs.csv 记录帧 0、5、8 的逐字段摘要，pre 取控制前车辆状态。reference_job 为同场清单中首个回合，源场为 root，额外保留场无 root 重置时为该场首个联合头。input_match 要求三个起点全部字段一致。queries、ticks 和 events 三份 JSONL 压缩表分别保存逐查询、逐执行拍摘要和原生事件。原始轨迹、实体状态和渲染输入在服务器保存，未上传。
- audit/status.csv 按任务键登记状态。audit/cost.json 记录独占设备租用起止时间、设备数及命令。按匿名设备分别计费，检查同一设备的区间互不重叠。覆盖加载、等待、保存、首次真实任务及退出。meter 只记录所用设备的匿名槽位。

## 服务器入口

[scripts/workflow.sh](scripts/workflow.sh) 为等价串行执行命令，需独立空目录及授权环境。O 是私有输出根目录，R 是仓库，Y 是 A 轮研究根目录，P 是原训练运行时，OFF 是 NavSafe 目录。H 和 H15 为上一阶段的两个私有档案。其余变量按 Stage 1.5 的[服务器接口](../../h2h3/stage15/results/REPRODUCE.md)设置。另需 LOCAL 独立暂存根、LAUNCHER 稳定启动器、ONE 与 PAIR 和 NATIVE 可用设备号列表、PORT 初始端口、RENDER 原生渲染入口。启动器在私有副本中改用非登录 shell。具体环境标识、GPU 编号、访问凭据和服务器路径不随代码发布。

续跑须使用同一个 O 和原锁。只执行需要的命令，核验后跳过已完成分支。训练以完整 100 步任务为恢复边界。中途退出且存在不完整更新日志时拒绝覆盖和自动重放。原生回合以独占票据计次，已签发任务不再启动。预算账本包括硬超时的预留项。保留历史与本轮所有停止标记。


## 本轮并行执行记录

本轮先在同一节点串行计量 P1 核心、P1 补充、P2 双卡和 P3 双卡。原生评测主队列使用 6 张卡，最多 24 个独立环境。首两个真实回合兼作接口冒烟，12 个父头回合验收后再发学生任务。按用户追加的并发要求，调度器从未启动的学生任务中一次性取出 14 个独占票据，交给另外 12 张卡。配置和票据见 audit/parallel.json。匿名节点 A 的另两卡承载 pool3，节点 B 的八张共享卡承载 pool1，节点 C 限用两卡承载 pool2。追加任务与主队列使用同一权重映射、评测脚本、环境检查和结果键。设备并发不会改变每票只启动一次的限制。

scripts/workflow.sh 给出单队列等价入口。实际并发时在主队列运行期间，先由 reserve.py 独占尚未发出的票据，再以 parallel.py 绑定清单，使用 lease.py 包裹并行启动命令。FIRST 和 LAST 对应 parallel.json 各组起止行号，第三项为设备数。并发租用以 cap.py 控制主队列剩余预算，先按并发每卡时限预留，退出后按实际计时返还余量。真实进程命令、执行时间、匿名设备映射见 audit/cost.json。追加分配为本次运行时调整，不能在票据已发出的目录再次执行。

## 工程异常与原始尝试

- 调度准备阶段曾发现核心清单未覆盖整个历史 L 背景。训练前将实际用到的额外分支纳入单独的缓存核验表。未改变核心清单和选组。
- e063 和 e064 的 CPU 求值进程在组装相机输入时出现长时间内存分配阻塞。只在这两个进程设置 NUMA 亲和性，并用调试器调用进程级 PR_SET_THP_DISABLE 关闭透明大页。未修改系统配置、模型、仿真数据或其他进程的内存策略。操作摘要见 audit/process.json。启动器的局部计时上限从 780 秒调到 1,350 秒，预留总额仍由 8 GPU·小时控制。最后一个仍在运行的子进程由 extend.py 接续计时，期间只暂停了两层本地计时父进程。计量覆盖完整区间，新增的采样在 pool2_extra.csv，未重新开始回合。audit/extension.json 保存本次预留变动。该项是本次机器上的临时处置，不作为默认启动参数。
- 初版主队列使用非阻塞文件锁。个别取任务线程在阶段切换时退出，取票前的锁冲突与评测任务失败分别登记。audit/engineering.json 保留工程异常摘要，audit/cost.json 中的 status 是启动器进程退出码。回合是否完整以票据、独立执行记录、模型校验、原生 validate_episode 和逐回合文件摘要为准。原执行入口为 episodes.py。发布的 workflow.sh 对同一个入口加 dispatch_guard.py 的等待锁，防止重放时因瞬时争用退出，不改变任务顺序约束和推理路径。
