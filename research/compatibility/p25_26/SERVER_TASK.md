# P25–P26 服务器执行单

目标仓库 IDayday/alpamayo-2-Edge---RL，分支 main。按 [固定队列](design/)、[槽位实现](slots.py) 和本页实现、运行、断点恢复、归档原始记录并推送。无需阅读研究结论来决定跑什么。

**工作范围**　服务器只做实现、实跑和提交。不要做数据分析、计算胜率或配对差、排名、绘图、撰写报告或根据成绩调整任务。不运行 observations.py。不计算或核验哈希，不做文件校验、校验清单、预检、测试套件、额外复验。不按成败重跑。不启动 P12b、旧轮次工作流、全量训练或新训练采集。保留设备授权、并发锁、资源边界、STOP/PAUSE 和正常的异常恢复。

## 1　接入已有资产

保留现有无关改动，快进同步 main。从仓库根目录工作。沿用 P23–P24 服务器的 Y、P、H、OLD、OLD456、OLD789、OLD1012、OLD1314、OLD1516、OLD1718、OLD1920、OLD2122、OFF、WE_MODEL、FEATURES、EMBED_CACHE、LOCAL 及设备配置。OLD2324 指向**上一轮私有运行目录**。先保存上一轮 O 的位置，再给本次 O 设置新的独立实验盘目录。旧目录只读，不将权重、编码或私有路径写入仓库。

```bash
export R="$PWD"
export PYTHONPATH="$R${PYTHONPATH:+:$PYTHONPATH}"
export PLAN="$R/research/compatibility/p25_26"
export OUT="$PLAN/results"
mkdir -p "$O/plan" "$OUT/scripts"
cp "$PLAN"/design/*.csv "$O/plan/"
```

以 [P23–P24 的训练及执行代码](../p23_24/results/scripts/) 为基础，在本轮 results/scripts 适配，提供 run.sh all 和按阶段恢复入口。实际执行 `bash "$OUT/scripts/run.sh" all`，保持任务运行到所有可执行工作结束。不运行上一轮 run.sh。并行允许的旧头任务与 P26 训练，整块的两个换头都可用后才运行该块，不能按成绩决定先后。技术阻塞只影响依赖任务，记录 job、run、异常类型和原因，其余继续。不要只提交排队脚本。

| 表 | 执行约定 |
|---|---|
| heads.csv | 37 个逻辑头。root 取 RC102。OLD1920、OLD2122、OLD2324、new 分别读对应目录或 O 下 train/<run>/<step>.pt |
| train.csv | 仅 10 行 P26，全部从 OLD2324 对应 init_run 的 100 步完整状态续到 260 |
| sources.csv、pool.csv | 四条旧训练 Capture 的缓存键、每个接收者的 200 个分配。无当前轮门控 |
| episodes.csv | 唯一仿真队列，249 次。Noise 48、Swap 16、Reset 8、Source 44、Transfer 68、Side 65 |
| prior.csv | 仅归档 28 条旧引用。不要再运行、复制为新 episode 或做分析 |
| dense.csv、fm4.csv | 只针对十个新头。keep.csv 和 retain.csv 沿用旧面板和 K 池 |

## 2　旧脚本需改的地方

1. jobs.py、cache.py、train.py 以及导出和调度的路径映射加 OLD2324。root 按上轮 OLD/A/root.json 的 snapshot 读取。在 jobs.spec 使 root 具有 heads.csv 的完整字段。按 head 和 step 区分同 run 的不同快照。control、worker、调度器和导出阶段表改用本轮阶段。去掉依赖 Capture、gate、alias 和旧训练前缀的调度逻辑。本轮没有别名、空训练臂或来源回退。
2. Slow、Half 和三个 Pool 臂按相同 seed 恢复 OLD2324/train/<init_run>/100.pt 与 state_100_rank{rank}.pt，沿用 P23 train.restore 的 FP32 master、BF16 发布值、AdamW 内部步及动量、模型模式和每 rank RNG。中断后仅从自己的最近进度恢复。若完整状态恢复遇到技术失败，标记 blocked，绝不以权重初始化新优化器补跑。
3. 推荐直接读 OLD2324/live/live_D3_<供体seed>_<ok或fail>@<frame>.json 及其 name 对应的 .pt，保留旧符号链接指向的训练编码。若私有运行盘只保留原始 Capture，可按 sources.csv 从 OLD2122/native/<source_job>/<原已评分尝试>/ 的 encoded/<frame>.pt 和 ticks.jsonl 重新物化到本轮 O/live。按旧 [sources.build](../p23_24/results/scripts/sources.py) 的上下文和 response_rows 提取，保留 provider 来源字段，不运行文件校验流程。所需源不可读且无法从同一训练缓存恢复时，仅阻塞依赖它的臂。不得改用其他重置、补采或使用评测轨迹。
4. 供体 44 的 ok/fail 分别是 rep2/rep1，45 是 rep1/rep2。十个时点固定为 8、13、18、23、28、33、38、43、48、53。每格使用同一训练捕获的完整 kv、blocks、vs、native、feat、pos、n、t0、ctx、alpha 和 base。标签仅用于来源映射。保留样本 role=retain、repair=False、mass=1。禁止重新用接收者生成参考、跨历史拼动作、重复乘抽样概率，或把供体的 AdamW 状态用于接收者。

## 3　训练与观测

将旧 prepare.py 与 cache.py 的 materialize 导入改成本轮。槽位逻辑已给出，直接读取 [P24 实际 Both 槽位](../p23_24/results/P24/slots.csv.gz)。不用生成 fresh 抽样，不触发任何早期门控。

```python
from research.compatibility.p25_26.slots import materialize, sampling_seeds
seq = materialize(job)
i = (k - 101)*8 + 4*rank
ss = seq[i:i+4]
rate = learn.rate(k, cfg)*float(job["lr_scale"])
```

- 仅 k=101…260。每个顺序五臂共用相同原槽顺序。根据最终 row 键获取真实 sample_name、sample_role、n、ctx、alpha、base、特征、来源和掩码。保留 original_row、active 和每 rank 的 pad_length。按 padding_group 和 rank 统一取旧模板 padding 与可用输入所需长度的较大值。缓存按需分页。
- Slow 只将全局学习率乘 0.5。Half 每相邻两个本场修复槽保留一个，另一个前向后乘零。PoolOK、PoolFail、PoolAll 仅替换本场 200 槽，由 slots.pool 和 design/pool.csv 给定。两个供体的同一时点平均曝光。其他三个场景、K、位置和全局分母 8 都不变。
- 两个 rank 每人四槽。延续原 3,000 步时钟、seed + 1009*k + 1000003*rank、denoising_ids(4,k)、梯度裁剪 1、cap=0。沿用 [splitloss](../p23_24/results/scripts/cache.py)，修复 C + 0.065(D+V) + 0.15I，保留 C + 0.55V + 0.45D + 0.05P。每 10 步存可恢复进度，保存 260 步头和完整 rank 状态。每条 160 步，合计 1,600 步。
- 只跑表中的 dense 十相位原行、FM4 的 48 输入和四条 62001–62004 动作流。保留 P23 格式的逐行原始值。不把自主评测偏移应用到 FM4。

## 4　自主仿真

沿用 P23 原生十步单轨迹、0/5 帧预热、第 8 帧首控、10 Hz、5 帧重规划、LQR 与交通设置。eval_seed=0，按每行 action_offset 设置独立动作 generator，文本和全局随机流仍为 frame。使用完整 0 帧重置，所有任务无专家接管或训练采集。按 block 在同一 lane 依 position 执行，独立块并行。Root 仅执行表内单列任务。

```python
general_seed, action_seed = sampling_seeds(episode, d["frame"])
torch.manual_seed(general_seed)
diffusion_kwargs = dict(inference_step=10,
    generator=torch.Generator(device="cuda").manual_seed(action_seed))
```

- Noise、Transfer、Source、Side 和 Reset 按各行 head 全程运行。Reset 是预定的独立 rep2，只有 8 个，不能引用 rep1。原样记录每次真实评分。不得用不同偏移替换失败。
- Swap 复用 [P21 的换头逻辑](../p21_22/results/scripts/)。0 帧加载 initial_head，**第 58 帧预测前**改用 head，切换后保持到终止。保持现场、历史、控制器状态和所有噪声时钟不变。预测端和任务就绪同时处理两个头，保留 actual_swap 和实际使用的逐查询 head。若切换前正常结束，保存真实官方结局和 prefix_ended，不能换时间或重试。
- 原始 ticks 保留 pre.position、heading、speed、控制、终止事件。逐查询保留 general_seed、action_seed、action_offset、实际 head、计划轨迹与时间索引。仅输出原始观测，勿计算横向量、方向排序、汇总或执行任何科研判断。

## 5　提交

在 research/compatibility/p25_26/results/ 提交 scripts、plan、实际参数与来源、各阶段 status.csv 或统一状态表、资源耗时。P26 提交 slots、steps、初始化和检查点元数据、dense、fm4。各仿真阶段保留 episodes.csv、dispatch.csv、events、queries、ticks 和受阻原因。沿用既有脱敏及 gzip 分片。大模型、优化器、图像、私有缓存、设备凭据和绝对私有路径留在服务器。

提交范围仅本轮 results/ 代码及原始记录。完成后 push 到 main，不强推、不覆盖无关改动。最后只回复实际执行阶段、提交链接、结果目录和技术阻塞。
