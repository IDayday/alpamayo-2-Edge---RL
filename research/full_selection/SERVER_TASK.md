# 服务器执行单｜NavSafe A 库全量示范选择

仓库 IDayday/alpamayo-2-Edge---RL，分支 main。只做实现、运行、脱敏导出、分批 commit 和 push。研究判读和下一阶段决策不交给服务器。

## 0　立即暂停旧计划

停止派发 P29、P30 和它们的 Interface、Risk、Reset、dense、FM4 等关联任务。旧目录的生成器已暂停。若专属 P29–P30 调度已经启动，使用该轮独立 O 的 PAUSE 或原调度器等价的可恢复暂停，停止发新任务，在安全边界保存运行进度。不影响其他工作区、其他 O、共享推理服务或历史结果，不删除断点。没有旧队列就无需创建。仅执行下述 full_selection 任务。不得启动任何 C 轮补训、第二次分组、减半学习率、跨域或其他候选。

**不做数据分析**。不统计成绩、排名、提升、均值、胜负、修复率、显著性或门槛，不挑选模型或分支，不解释现象，不写研究结论。只运行固定的算法前向、训练和原生仿真，记录程序直接输出。**不核验哈希或校验文件**。不运行校验、散列、清单验证、历史审计、额外预检、自动复核、复现实验或外部通知流程。保留服务器既有的设备授权、进程锁、并发上限、暂停和故障恢复。技术错误依据程序实际执行状态处理。

## 1　工作区与入口

1. 安全快进至 origin/main，保留本地未提交工作和现有服务。必要时用独立工作区。只把本轮实现和结果写入 research/full_selection/results。保留 P29–P30 的暂停状态。不要启动仓库根目录的 train.sh。
2. 沿用原 A 轮和 Stage 1 的 Y、P、WE_MODEL、EMBED_CACHE、LOCAL、FEATURES、仿真环境、设备与调度配置。Y 指 A 轮私有工作区，与分配臂名称 Y 无关。O 指本次独立持久目录，重启沿用同一 O。完成旧任务暂停后，用新的私有配置设置 O，不能把原 O 当作本轮目录。旧环境脚本不能把 O、PLAN、OUT、CODE 改回历史位置。私有配置不入库。
3. 在 results/scripts 下实现适配器和统一入口 run.sh，支持 all、resume 和独立导出。下列命令从仓库根目录开始。首次生成计划后，重启从原进度继续。完成适配后实际执行到结束。

```bash
export R="$PWD"
export PLAN="$R/research/full_selection"
export OUT="$PLAN/results"
export PYTHONPATH="$R${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$O/plan" "$OUT/scripts"
python3 "$PLAN/plan.py" "$O/plan"
bash "$OUT/scripts/run.sh" all
```

[plan.py](plan.py) 只读既有的分支编号、每场候选数、case 和 drive。输出 train.csv、heads.csv、menus.csv、episodes.csv。它不会读取训练成绩、生成旧队列或自行追加实验。固定训练与头列表另见 [train.csv](design/train.csv) 与 [heads.csv](design/heads.csv)。任务名、训练顺序、实际路径和运行进度分开保存。

| 执行对象 | 正常预算 |
|---|---:|
| 固定目标前向 | 七份分配 L、J、N、R1、R2、X、Y 各一次。N2k 和 N 同分配 |
| 原生训练 | 10 份，两个顺序各 N、R1、R2、X、Y。每份 3,000 步，最多新增 30,000 次更新 |
| 权重 | 10 个新终点、N 同次第 2,000 步两个端点、四个已有 L/J 权重 |
| 原生自主驾驶 | 每头 280 场各一次，16 个端点共 4,480 个分配，禁止按成败复跑 |
| 固定训练缓存前向 | 16 个端点各一次，按第 5 节逐行输出。无需新仿真 |

## 2　复用资产与分配

- 参考 [Stage 1 的实际训练路径](../h2h3/stage1/METHODS.md) 和 [common_h.py](../h2h3/stage1/scripts/common_h.py) 的映射。父模型是 A 轮 RC102，即原 A 轮 base.M 的 snapshot。按 Y/reports/root/rows.json 的键排序，从 1 开始构造 c001 至 c280 到本地 token 的 ts。root、rootR 是分析参考，均不重跑。
- 使用 Y/study/main 下的 library.json、tune.json、原 192 维响应基与 proxy.pt、既有 Y/features 和分层特征缓存。原 A 库 46 个修复场景、562 个局部候选、221 个训练保留场景。不要套用 Stage 1.5 的 543 条过滤器、后续保留池或 P28 的四场配置。不要再搜索专家、渲染示范或换新库。只为实际缺失且能从原输入重建的单个特征恢复缓存。
- 以 [forward.py](forward.py) 的 assignment 得到 token 到 owner 的字典。menus.csv 的 L、J、R1、R2、X、Y 都是从零起算的场内下标，取 book['groups'][ts[case]][j]。N 直接读取 Y/training/nearest/design.json 的 assignment 或同一归档选择；禁止用 L 代替、重新优化或换顺序后重抽。N2k 就是 N 的同一条轨迹。所有方法使用一整条原示范，不能把不同历史与目标拼接。
- 两个顺序为 1222241 和 1222242。旧端点分别是 Y/training/{local2,joint2,local3,joint3}/result.json 的 snapshot。旧终点缺失先用对应原归档副本。找不到就只阻塞该头，不重训 L/J，不用 40 或其他权重顶替。
- 旧 N、L、J 首顺序、原 G01/G10、C 库只留历史索引。新臂若服务器已保存同一实验身份、分配、父模型、顺序与原配方的成品，可按原作业元数据直接引用并在本轮同批评测。没有明确的原任务身份就按新计划运行。无需扫描、核验或校验文件。

## 3　固定目标前向与第一笔提交

在启动本轮新训练和评测前，先保存并提交本轮实现、实际七份分配及原始目标前向结果。前向只用原 A 库训练输入，不能读学生分数、主回合结果或任何旧成败标签作调整。

1. 适配 A 轮已有的 choose 缓存和 [basis_h.py](../h2h3/stage1/scripts/basis_h.py) 的矩阵接口。只取原 B、各 owner 的 H、q、d。不要调用含审计的旧入口。若 H、q 已缓存，直接用原值。d 可由 [forward.cached_terms](forward.py) 读取含质量的 alpha 与 y 产生。所有输入传到 CPU 的 NumPy float64，H 和 q 使用相同的原始 owner 顺序。Stage 1 旧 matrices.npz 只覆盖部分分支，不能将缺失分支清零。
2. 若原始 Gram 尚无缓存，只在原 A 公共基底上按需要的 owner 前向。按 proxy.keys、lengths 切片，令 T = proxy.A @ C，其中 C 为已有 1026×192 基。把每行的 11 个通道铺平为 T 的观测维，alpha 和 y 同序铺平。H = Tᵀ diag(alpha) T，q = Tᵀ diag(alpha)y，d = Σ alpha·y²。此处使用选择器原质量，不能套训练抽样时的除概率修正。先验取原 B，或用原 221 份保留 Gram 的等权均值乘 0.6×46 再加单位阵。不要重拟合投影、改权重或另做选择。
3. 每份分配按 c 编号升序取 owner 列表。用 forward.forward(owners, gram, B) 原样输出 distance、independent、shared 三个模型标量，写 results/predictions.csv。每臂一行，不比较、不排序、不求相关性。同步保存匿名分配和错误状态，不上传矩阵、KV 或 token。先 commit/push，此后不按结果改预测。续跑时直接沿用第一笔提交与本地进度，不重新产生预测。若个别缓存不可取，先记录对应 blocked 并提交，独立训练和仿真继续。不可在看到结果后回填为预先预测。

## 4　训练与断点

- 参考 [fit_h.py](../h2h3/stage1/scripts/fit_h.py) 的训练主体，调用原学习器 learn.train 和原分区算法。仅复用运行函数，移除旧作业的校验、冻结副本、DRIFT、特殊 G01/G10 限定、分析、自动通知与旧路径副作用。不要直接执行旧 fit.sh、audit、freeze 或验证脚本。设备身份与锁沿用授权环境。所有新产物重定向到 O/training/<run>。
- 用 Y/training/local/design.json 为配方模板，替换运行名、输出目录、assignment、seed。使用 learn.order(book,assignment,tune,2,3000,seed) 生成两 rank 的原分区。每次均从同一 RC102 发布权重开始，优化器独立重置，不从 L/J、R-CSD、P28 或另一训练顺序热启动。不同分支可能有不同的前序帧、历史、命令、长度和标签，按原有分位采样，不强制同帧、同前缀或同标签。
- [原生 A 配方](../ALGORITHM.md) 固定 world=2、global batch=8，每步 5 个修复库位置含前序、3 个保留位置。冻结 VLM 和动作网络前 23 层，更新 23–27 层、末端 norm 与动作输出。原 tracking、depth=5、ns=4、preserve=1、cap=0。FP32 master、fused AdamW、零权重衰减、全局梯度裁剪 1，学习率 8e−6，预热 80，末 900 步沿原余弦降至 1.6e−6。不要移植 B/C 的命令梯度上限。每步原去噪时点 (floor(10j/4)+k) mod 10。
- 每 500 步保存可恢复的当前状态和进度，保留 FP32 master、发布值、优化器、各 rank 随机状态及数据游标。可滚动保存最近完整状态。N 在绝对第 2,000 步额外保留发布权重，不改变 3,000 步学习率时钟、不中断原训练。所有新 run 保留第 3,000 步终点。不要启动名为 N2k 的独立训练。使用与原训练隔离的随机流和进程做额外前向。

## 5　固定输入读数与闭环

1. 对七份分配的分支并集，以 (case,candidate,frame,role) 定位实际 repair 行，另加原 221 场的四个 keep 输入。相同图像特征可共用，控制上下文和目标按原分支保留。所有端点在相同面板上用原缓存一次前向，固定四个去噪索引 0、2、5、7。沿用 learn.packed 和跟踪器，参照 [splitloss_parts](../compatibility/p27_28/results/scripts/cache.py) 的单路径分量，不走其调度和双噪声流程。保留逐行 C、原 prob、有效掩码、角色、头、分支、帧和 D/V/I/P 原项。C 使用原训练时逐行权重，保留行以父输出作目标。只交逐行前向，不算集合平均、不作比较。不额外跑十相位、FM4、原生静态噪声扫描或新教师。
2. 按 [evaluation_h.py](../h2h3/stage1/scripts/evaluation_h.py) 中原 A 的 pool_base.py/episode_base.sh 环境适配原生驾驶，不调用其校验、历史硬编码锁项或分析入口。使用原相机和交通、LQR、原生单轨迹、十步采样。0、5 帧预热，8 帧首控，10 Hz、每 5 帧重规划，eval_seed=0，保持历史原始帧采样惯例，额外动作偏移为 0。全程不换头，不使用专家或额外模块，无旧推理结果回放。
3. episodes.csv 的 block 是同一场景、同一训练顺序的八头块。每块在同一 lane 按 position 顺序独立重置执行。280 场的八种位置轮转，各头在各位置出现 35 次。块之间并行，优先在两顺序内都齐备后按表派发，也可先处理已齐的顺序。某头技术性阻塞时记录空位，不能拖住其余任务。不得复用历史成绩替代本批回合。
4. 只按作业状态恢复。遇技术故障保留原尝试和错误，可修复后仅续缺项。自然碰撞、驶离、失败、到达或其他正式终止都不重跑。记录模型和路线回退、不可评分和缺失，禁止用其他端点顶替。就绪项执行完毕后收尾，不等待无法满足的依赖。

## 6　提交格式

- results/scripts/、results/plan/（本轮匿名菜单、实际分配和任务表）、predictions.csv、status.csv、resources、技术错误与恢复记录。对同名公共字段固定单位和匿名 case 映射。
- training/ 下按 run 给出父头、实际读取的分配、训练顺序、槽位、前缀身份、实际 step、学习率、损失项、梯度、计时与断点索引。按 head 保存 fixed/ 逐行前向。允许压缩分片。
- native/episodes.csv 每行保留 job、block、position、case、head、arm、train_seed、step、eval_seed、尝试号、真实权重来源别名、状态、回退、官方 success、goal、终止原因和帧、contacts、责任字段、DS、route、comfort。保留原始评分事件、调度与实际查询种子。大体积逐拍调试日志留在私有 O，按匿名 job 建索引。
- 分实现与预测、训练、原始回合及最终状态提交。只暂存 research/full_selection/results 的本轮变更并 push origin main，不强推。禁止上传模型、优化器、私有路径、密钥、原场景标识、相机图像和大型缓存。保留其他人的修改。
- 最终只报告提交链接、实际完成任务数、复用情况、实际新更新和仿真次数、技术阻塞、恢复入口。禁止给出结果分析或自行启动后续任务。
