# P27–P28 服务器执行单

目标仓库 IDayday/alpamayo-2-Edge---RL，分支 main。只实现、运行、导出和推送。固定队列在 [design](design/)，[slots.py](slots.py) 给定训练抽样及每次查询的采样种子。研究侧已经完成上轮分析。服务器不运行 observations.py、历史报告程序或任何结果分析，不计算成功率、配对差、排名、研究判据，不画图、不写结论、不改下一轮计划。不核验哈希、不做文件校验、不生成校验清单，不跑额外复验。仅记录实际任务状态、资源和错误。

## 一　工作区与恢复

保留他人修改和运行中的服务。在本地 main 快进同步，必要时用独立工作区。只在本轮目录增加代码与结果。沿用 P25–26 的设备授权、锁、并发限制、STOP/PAUSE、日志和调度配置，不沿用已完成任务的队列。不要触发旧脚本中的通知或校验操作。

1. 沿用上轮环境的 Y、P、H、OLD、OLD456、OLD789、OLD1012、OLD1314、OLD1516、OLD1718、OLD1920、OLD2122、OLD2324、WE_MODEL、EMBED_CACHE、LOCAL、FEATURES 以及仿真和设备相关变量。先把上轮 O 的位置留作 OLD2526，给本轮 O 新设一次持久位置。重启时继续用同一个新 O。服务器本地配置和路径不入库。
2. 复用 [P25–P26 的执行代码](../p25_26/results/scripts/)，在本轮 results/scripts 下适配并提供 run.sh all。若使用私有代码镜像，CODE 指向本轮镜像，O/env 内不可再把 PLAN、O、CODE、OUT 改回历史地址。创建新的调度、日志和状态目录。下面从仓库根目录开始，O 由本轮私有环境提供。

```bash
export R="$PWD"
export PYTHONPATH="$R${PYTHONPATH:+:$PYTHONPATH}"
export PLAN="$R/research/compatibility/p27_28"
export OUT="$PLAN/results"
mkdir -p "$O/plan" "$OUT/scripts"
cp "$PLAN"/design/*.csv "$O/plan/"
# 完成本轮脚本和私有运行配置后实际执行
bash "$OUT/scripts/run.sh" all
```

3. 并行释放 P27、Root、四个 Prefix 和训练输入准备。每条完整前缀落盘后才放行对应后段。Single 和 Slow 只依赖原路径，Mean、Coin、Tail 还需同组所用输入的第二路径。依赖就绪立即调度，不能让旧 dispatch_train.py 的单次扫描遗漏后段。评估按同块同 lane、position 升序执行，块之间可并行。所有成绩都不改变后续任务。
4. 按 job、run、step、rank、输入与动作种子恢复。对已完成项直接复用，未完成训练从各自最近完整断点和游标继续。技术失败隔离到具体作业，修复运行问题后只续缺项。缺依赖时保留对应错误、受影响的作业和恢复命令，其他可用任务继续。就绪项全部完成再退出。不得以成败决定重跑，不能因部分 blocked 一直等待。

| 固定表 | 数量与用途 |
|---|---|
| [heads](design/heads.csv) | RC102 一份、旧头 8 个、新头 24 个。按 head 与 step 取权重，同 run 的 100 与 260 不能串用 |
| [train](design/train.csv) | Prefix 4 行各 100 步，Fit 20 行各 160 步，合计 3,600 步。steps 是绝对末步 |
| [panel](design/panel.csv)、[retain](design/retain.csv)、[keep](design/keep.csv) | 8 个训练分支、17 个保留训练场、48 个固定 FM4 输入，三表各自独立 |
| [episodes](design/episodes.csv) | P27 32、P28 192、Risk 48、Reset 8、Root 18，合计 298 次独立自主仿真，全部 mode=full |
| [dense](design/dense.csv)、[fm4](design/fm4.csv)、[probe](design/probe.csv) | 各 24、24、208 行。Probe 是静态前向，不启动仿真 |

## 二　P27 不训练、不换头

旧权重路径沿用 [jobs.checkpoint](../p25_26/results/scripts/jobs.py)。44、45 的 B100/Both 共用 OLD1920/train/p20b_<seed>_D3_B 的 100.pt 与 260.pt。46、47 从 OLD2324/train/p24start_<seed>_D3_B100/100.pt 和 OLD2324/train/p24_<seed>_D3_Both/260.pt 取。RC102 读 OLD/A/root.json 的 snapshot。禁止重训旧头。

将 [predict456.py](../p25_26/results/scripts/predict456.py) 的 sampling_seeds 导入换到本轮。固定全局种子等于帧号，动作 generator 使用本轮函数的第二个返回值。P27 在第 58 帧查询前只切到 suffix_offset，之前用 action_offset。文本、视觉、控制器与状态继续，模型权重全程不变。不能调用旧换头逻辑重装模型或重置模拟器。两条对角流也按本批队列从零执行。其他阶段两个偏移相同。

每个 block 的 4 条 P27 任务使用同一 head，主键必须用 job。把 assignment、动作种子、实际偏移、实际查询帧、首次使用后段的帧号或未触发原因写到原始事件与查询日志，避免旧导出器把前段偏移填满全程。提前结束正常归档，不补跑。

## 三　P28 输入、缓存和优化

### 1. 保持抽样配对

沿用 [A 库接口](../p25_26/results/scripts/cache.py)，book 取 Y/study/main/library.json，tune 取 Y/study/main/tune.json。通过原 cases()、branch_data 和 learn.entries 读取指定零基索引、原生首帧和专家后缀。不得替换候选或复用 P25 的供体采集。保留缓存通过 EMBED_CACHE、LOCAL、FEATURES 按原 name 读取。沿用原先 ctx、去噪缓存、有效掩码和 tune 的训练权重。位置概率已体现在抽样中，不能再次乘入 loss。

```python
from research.compatibility.p27_28.slots import materialize, sampling_seeds
seq = materialize(job, book, ts, learn.entries, rows("retain"))
i = 8 * (k - int(job["init_step"]) - 1) + 4 * rank
ss = seq[i:i+4]
```

同组、同顺序从完全相同的 260 步抽样中取段，Prefix 用 1–100，Fit 用 101–260。每步两 rank 各四槽，5 个场景槽和 3 个 K 槽。每条 Fit 每场 200 个槽、K 共 480 个，场景槽可抽到 before。仅实际 role=repair 且 pair=1 才调用第二路径。保留原行、位置、真实角色、键名和两 rank 的 padding。同一 padding_group 每 rank 对齐所需长度，缓存过大可分页。旧 prepare.py 的固定 100/260 元数据改读 train 表。

### 2. 只生成缺少的第二条训练路径

- 先由已给定的槽位求出需要的唯一 repair 行。路径 0 直接用 RC102 的原特征。路径 1 同样使用冻结 RC102，在同一条历史的完整动作采样条件下，用独立 CUDA generator，种子为 frame + 460003，十步原生动作采样。保留其自己的 native、blocks、vs、feat、pos、n、kv 和 t0。同条件的视觉前缀、KV、位置和初态可共享。私有缓存按父头、原 owner、name、frame、动作流区分，跨种子和三臂复用，每个输入的新路径只建一次。
- 优先从已有同输入完整动作条件或已存同流原生特征读取。如果只有 A 库原始训练输入，按原图像历史、导航、姿态、文本随机流及原上游实现恢复同一前缀，参考 [P7 的冻结编码](../p789/results/scripts/encode.py)、[原生采样捕获](../p21_22/results/scripts/predict456.py) 与 [FM4 重用采样参数](../p25_26/results/scripts/fm4.py)。动作路径改变后必须实际重跑冻结动作网络，不能只更换末层噪声或复制旧 blocks、vs、native。不要把只含末五层的训练 KV 当成完整 28 层条件，不能从旧 xy 或控制命令伪造另一条路径。
- **依赖限制**　GitHub 只提供接口，完整视觉条件是否仍在服务器由实际读取决定。若某输入确实无法从同源缓存或原训练记录恢复，标记对应双路径作业 blocked。保留不依赖该输入的实验。禁止重新驾驶采集、从评测轨迹取训练输入、用不同历史替代或悄悄降低为单路径。只记录匿名行号和错误类型。
- 训练路径 1 和 0 的专家 ctx、alpha、有效掩码完全一致。不同噪声不重采样目标、不重算可靠性权重。冻结特征与父动作不接收梯度。**训练不用** P27、P28 自主、FM4、Probe 或 Reset 的偏移和输出。

### 3. 训练臂与损失

沿用 [train.py](../p25_26/results/scripts/train.py) 的 native action head、Master 和 restore。每个 Prefix 从 RC102 初始化一次，冻结 VLM 和动作网络前 23 层，AdamW 新建。Prefix 末同时持久保存 100.pt、state_100_rank0.pt、state_100_rank1.pt 和恢复元数据。Fit 从新 O/train/<init_run>/ 读这三份状态，在原 restore 的路径上恢复 FP32 master、发布值、优化器、时钟、模式和 RNG。不能给 Fit 重置 AdamW。旧 initial_root 映射须加入 new。保留每 10 步可恢复进度以及 100 和 260 步完整状态。

用原 3,000 步时钟、learn.rate(k,cfg) × lr_scale、seed + 1009*k + 1000003*rank、denoising_ids(4,k)、全局梯度裁剪 1、额外 cap=0。两路同一 phase 与去噪时点。额外前向应隔离随机数，不推进其他槽、后续步或环境的随机流。修复行先以原 splitloss 计算 C、D、V、I。必须返回可微分的逐行 C 和 G，不可将原 details 中 detach 的日志列回接到训练。

```python
# c0, c1, g0, g1 只含有第二路径的 repair 行，每项都对学生保留梯度。
# g_r = 0.065 * (D_r + V_r) + 0.15 * I_r
if arm == "Mean":
    control = (c0 + c1) * 0.5
elif arm == "Coin":
    w0 = 0.25 + 0.5 * coin.float()
    control = w0 * c0 + (1 - w0) * c1
elif arm == "Tail":
    control = 0.5 * (c0 + c1) + 0.25 * (c0 - c1).abs()
paired = control + 0.5 * (g0 + g1)
```

仅在双路径臂有对应行时执行上段。用可微索引将 paired 放回每个原槽位，不增加分母。Signed coin 用 slots 给出的 0/1，禁止另抽。Start、Single、Slow 的 repair 仍为 C₀+G₀。K 与 before 全部保持 C+0.55V+0.45D+0.05P。每 rank 按四槽求均值，梯度 all_reduce 后乘 0.5 再裁剪。Slow 只把 Fit 学习率乘 0.5。不得改步数、额外训练或扫描系数。

## 四　原生评测与交付

1. P28、Risk、Reset、Root 同样使用原生单轨迹十步采样，0、5 帧预热，8 帧首控、10 Hz、每 5 帧重规划。原 LQR 与交通设置不变。按表完整驾驶，RC102 只执行列出的 18 行。没有 Gate、Capture、别名和回退。不要因为某次不通过而调整后续任务。
2. dense 使用每行 branches 四个分支，不再走旧 D2/D3 panel_names。只用原路径 0 做十个相位的逐行读数。FM4 用 keep.csv、62001–62004 和旧 H/inputs 记录，原 root 的同流行引用既有结果，不重采。两套日志覆盖四个 Start 和二十个 Fit。旧控制器的 stage、步骤、进度、阻塞传播、dispatch 与导出均按新表改造。
3. Probe 固定每个训练分支第一个 role=repair 的原始输入，共 8 个。同输入由 root 和该组 12 个新头各跑两条独立原生十步动作采样，动作种子为 frame 加 730001 或 750007。只加载权重前向，保持视觉与文本条件固定，禁止更新缓存目标。每行导出原生动作、控制器输出、实际目标、掩码和同一 α 下的 C。单独阻塞不可恢复的输入，不能用其他帧顶替。该探针不得进入训练或决定是否执行。
4. 写回 results/scripts、results/plan、results/status.csv 和各阶段原始表。保存匿名初始化来源、训练槽位、两个动作流的实际前向与缓存来源、coin、控制与正则各项、实际权重、梯度与优化器步长、设备时间、额外前向数。自治仿真按上轮逐回合、dispatch、events、queries、ticks 归档，保留官方 success、goal、终止原因/帧、接触/责任、DS、路线、舒适度和实际随机流。dense、FM4、Probe 导出逐行原始数值。大日志分片压缩。状态与成本可累计，禁止计算科研汇总。
5. 按实现、已完成阶段和最终状态分批 commit 并 push origin main。只暂存本轮代码和结果，保留其他工作。禁止上传权重、完整特征、私有路径、标识、图像、密钥、私有环境和大缓存，不强推。最终只回报提交链接、实际任务数、实际更新数、仿真数、技术阻塞和恢复入口。
