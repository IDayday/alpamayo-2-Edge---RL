# 服务器执行单　P21a–c 与 P22

在 IDayday/alpamayo-2-Edge---RL 的 main 工作。[固定表](design/) · [槽位和门控实现](slots.py) · [上轮脚本](../p19_20/results/scripts/) · [成功历史编码参考](../p789/results/scripts/encode.py)

**只实现、实际运行、导出脱敏原始记录并提交推送。** 不做数据分析、方法排名、统计汇总、画图、研究判断或报告。不运行 observations.py，不计算或核验哈希，不校验文件，不执行校验清单、预检、测试套件或额外复验。不因实验得分调整、追加或重跑。保留已有服务器设备授权、任务锁、资源限制、STOP/PAUSE、技术异常处理和断点续跑。不要启动 P12b 或旧阶段工作流。

## 1　同步与入口

保留无关改动并快进同步 main。复用上轮容器、模型、双卡训练、NavSafe、原生推理服务、缓存和数据目录。沿用 R、Y、P、H、OLD、OLD456、OLD789、OLD1012、OLD1314、OLD1516、OLD1718、OFF、WE_MODEL、FEATURES、EMBED_CACHE、LOCAL 等上轮运行依赖。OLD1920 指向上轮私有输出根目录，O 指向独立的新实验目录，所有旧资产只读。

实验盘变量设置后，从仓库根目录执行。以下复制只用于首次启动。

```bash
export R="$PWD"
export PYTHONPATH="$R${PYTHONPATH:+:$PYTHONPATH}"
export PLAN="$R/research/compatibility/p21_22"
export OUT="$PLAN/results"
mkdir -p "$O/plan" "$OUT/scripts"
cp "$PLAN"/design/*.csv "$O/plan/"
```

适配旧脚本到 `results/scripts/`。实现 `run.sh all` 统一入口，同时支持 capture、prepare、train、evaluate、observe、export 和按任务恢复。实际运行 `bash "$OUT/scripts/run.sh" all`，持续监控至所有可执行任务结束。不要只排队。授权范围内并行，优先复用推理服务和训练特征。同一个物理任务只跑一次。独立任务不等待受阻任务。

| 清单 | 约定 |
|---|---|
| heads.csv | 50 个头。source=P19b/P20b 直接读取 OLD1920/train/<run>/<step>.pt，new 读取 O/train/<run>/260.pt。不能按当前评测 stage 推测权重 |
| train.csv | 最多 32 条续训。每行 steps=260 是绝对终点，init_step=100。只做 101–260，共最多 5,120 步 |
| capture.csv | 4 组训练采集，clock 为原专家的十个时点。对应调用已含在 episodes.csv |
| episodes.csv | 全部 230 个仿真任务。Capture 8，Early 16，Endpoint 184，Repeat 6，Swap 16。不另起任何回合 |
| dense.csv、fm4.csv | 只对新训练终点做原始观测。旧头引用历史观测。keep.csv 为 48 个固定 FM4 输入，retain.csv 为原 17 场 K 池 |

## 2　从已有训练状态分叉

参考 [train.py](../p19_20/results/scripts/train.py)、[cache.py](../p19_20/results/scripts/cache.py)、[jobs.py](../p19_20/results/scripts/jobs.py)。在代码中分开表示训练 run、推理 head、评测 job 及采集 capture_id。保留原容器启动、显存控制、软中止和重启逻辑。

- 每个新 run 在两张卡分别读取 `OLD1920/train/<init_run>/state_100_rank{rank}.pt`，调用原 restore，恢复 master、published、AdamW 一二阶矩、步号、训练态和 RNG。已有本轮进度则从本轮已提交的两 rank 状态继续。不能只读 100.pt 重建优化器或从 RC102 重训。缺必要状态且同一作业归档也不可用时标记受影响项 blocked。
- `init_run` 是优化器来源，`template` 是后 160 步训练样本序列来源。例如 ZB 从 Z100 恢复，使用 B 的后 160 步槽。P21、P22 分支互相独立，不能从另一条新分支的 260 步继续。
- 直接调用下列接口。probs 只在 quota/flat 中使用，取 D2 的 c152-12、D3 的 c080-8。遍历该分支的 learn.entries，仅保留 repair，键为 `分支@整数帧`，值为原概率。selection 只用于 window/span，生成方法见下一节。槽表直接使用仓库的 P19b/P20b slots.csv.gz。
  
```python
from research.compatibility.p21_22.slots import materialize, anchor
seq = materialize(job, probs=probs, selection=selection)
# seq starts at absolute k=101 even after a resumed run
i = (k - 101) * 8 + rank * 4
ss = seq[i:i+4]
```

- seq 已给出每行最终 row 和 active。每行按新 row 解析完整样本、真实有效长度、原始字段与系数，不使用旧 row 的上下文。旧样本沿用原 sample/feature/bank；live_ 行使用下节保留样本。保留实际训练顺序、每步每 rank 四槽、原 KV mask。各 padding_group 每个 rank 的 padding 取 old_pad 与所有新分支所需长度的最大值，记录实际 padding。尽量共用。若采集技术受阻不阻塞无依赖的训练。缓存按行去重，可分页加载。
- 仍用原 learn.rate(k,cfg) 的 3,000 步时钟、learn.denoising_ids(4,k)、seed+1009*k+1000003*rank、BF16 计算和 FP32 master、梯度裁剪 1、cap=0。所有槽执行相同前向，再按 active 屏蔽，局部分母 4、全局分母 8。不补样、不重归一、不中途重启 warmup。原 loss、K 和有效长度掩码不变。保留每 10 步的可恢复进度和最终 260.pt 及 rank 状态。
- P21a 的 AZ、BZ 关闭整个 c152，包括前序。P21b 的 K 只激活原保留池。P21c 以 20 个 repair 槽为块对指定分支做系统抽样，原 before 保持。P22 的 Stop 只屏蔽 c031 的 repair，保留 before。D3 的停止臂直接用 Peers。上述操作已经写入 slots.py。

## 3　Capture 属于训练，P22 只用这 8 次采集

每个 capture_id 对应两个固定 job，使用指定学生和 eval_seed=0 正常从头驾驶。只读取这两个训练回合触发以下预定门控。**Early、Endpoint、Repeat、Swap 和过往评测数据不得参加门控、训练或调整。**

1. 复用 [native.py](../p19_20/results/scripts/native.py) 的 full 路径产生官方元数据。mode=capture 也必须走完整评测输出，避免旧 camera/propose 的提前返回。采集时记录每次查询的原始输入和实际学生的十步原生缓存。可沿用 [encode.py](../p789/results/scripts/encode.py) 的模型 hooks，加载 capture.head 这一成功来源学生，不能强行加载 root。首选在原查询上直接保存 native、kv、blocks、vs、pos、feat、n、t0；也可缓存该次原始传感器请求并在入选后用同头、同帧随机流重放前向。禁止由匿名 queries.jsonl 猜图像或重新跑仿真凑轨迹。
2. 有效决策限定 f=8,13,…，当次查询及连续五拍实际控制都存在。保留完整 frame 编号。按设计同时跑完两次，将每个 job 的 rep、success、goal、contacts、fallback、valid_frames、status、job 传给 `anchor(capture, trials)`。门控只看严格成功、可用决策和原时窗，按 rep 取首个合格。两臂同源，Window 取原时点，Span 取覆盖全程的十个时点。门控是训练代码的一部分，不输出比较或分析。
3. 两次正常评分但均不合格时，Window、Span 都记录 gate=0，直接别名映射到 D2 Stop 或 D3 Peers 的训练及已有同场同 rep 评测和观测。保留 source_job、source_head，不能把引用算成新的重置。若两个臂恰好取得相同输入序列也可直接共用。若有技术故障、回退或缺输入，保留技术状态，受影响的两个学生保留臂记 blocked，其他任务独立继续。不能用新 rollout 替代失败。
4. 对入选的有效帧取五拍控制，用 [encode.context](../p789/results/scripts/encode.py) 的字段顺序生成 ctx。将 tick 的 pre.position 前两维、pre.heading、pre.speed、controller_pre、action 前两维、control.target_speed_mps 对应到 position、heading、speed、angle、action、control。保留原坐标与弧度，五拍 mask 全 1。与学生在该次查询上的真实输入、十个去噪状态、速度场和 native 配套。按 live_<capture_id>@<frame> 建单独缓存，私有数据不推送。
5. live 行按 [response_rows](../../reference/supervision.py) 传该学生的 native、feat、state、ctx，repair=False、mass=1，取 alpha 和 base，role=retain。无需构建 Q192、代理或重新拟合。调用原 splitloss 的非修复分支，以该行对应的 100 步学生为 native/vs 参照，使用 `C + 0.55*V + 0.45*D + 0.05*P`。不要把 live 行当成专家标签，不重复按抽样概率乘权。原 K 和 before 仍以各自原参考为准。Window/Span 的插入槽和帧索引由 materialize 给出。
6. Capture 任务与其门控记录单独导出。保证只有训练采集可为 live 行提供数据。入选帧号、源 job 和监督类型记录在实际训练槽中。

## 4　统一评测和导出

- 模式 full 包含 Early、Endpoint、Repeat，均为指定单头从头驾驶。Repeat 是独立的额外重置，必须用 job 与 stage 区分，不能按相同 rep 字段折叠。Swap 在第 0 帧加载 initial_head，在 swap_before_query 那帧推理前加载 head，只切换一次。沿用 [旧适配](../p19_20/results/scripts/predict456.py) 和 [运行接口](../p456/runtime.py)，禁止重置历史和控制器。未到切换点保留实际前段终止，记录 actual_swap，不补跑。
- 按 block 放同一 worker、lane，按 position 顺序独立重置，必要时等待同一 block 的可用头。不同 block 可并行。每回合 0、5 帧预热，8 帧首控，10 Hz，5 帧重规划，原生十步、单轨迹、帧号播种、LQR、半反应交通。除 Swap 外严禁中途换头。无专家、无在线选模。
- dense 继续使用 [P19–P20 的 panel_names](../p19_20/slots.py) 和十相位固定专家输入。FM4 使用旧 48 个输入、噪声 62001–62004、十步原生动作。仅保存原始量。旧快照只登记引用。按阶段输出原始读数，不运行预测、分析或评分排序脚本。
- 代码、实际参数和队列写至 `research/compatibility/p21_22/results/{scripts,plan}/`。按训练阶段 P21a、P21b、P21c、P22 输出 slots.csv.gz、steps、checkpoints 元数据、dense、fm4。按 Capture、Early、Endpoint、Repeat、Swap 输出 episodes.csv、dispatch.csv、queries、ticks、events；保留 capture gate、有效时点、实际引用与停止回退。用 job、head、run、step、seed、case、rep 和阶段建立对应。写 status.csv、运行时间和技术阻塞原因，独立 gzip 分片沿用 archive.py。
- 完成所有可执行任务，将本轮实现和脱敏原始记录提交并 push 到 main，只提交 p21_22/results 范围，不覆盖其他工作，不强推。权重、图片、原始传感器请求、KV、特征、优化器及私有路径凭据留在服务器。只回复执行阶段、提交链接、结果目录和技术阻塞。
