# 服务器执行单　P23–P24

IDayday/alpamayo-2-Edge---RL，main。[实验定义](README.md) · [任务 CSV](design/) · [槽位实现](slots.py) · [上一轮代码](../p21_22/results/scripts/)

仅实现、实际运行、归档脱敏原始记录并提交推送。不要分析数据、排名、汇总胜率、画图、写报告或按成绩决定后续任务。不运行 observations.py。不计算或核验哈希，不校验文件，不运行校验清单、预检、测试套件和额外复验。不根据成败重跑。保留现有设备授权、任务锁、资源限制、STOP/PAUSE、技术异常和断点续跑。禁止启动旧阶段工作流、P12b、额外专家采集或全量 3,000 步。

## 1　入口和资产

保留无关工作，快进同步 main。R、Y、P、H、OLD、OLD456、OLD789、OLD1012、OLD1314、OLD1516、OLD1718、OLD1920、OFF、WE_MODEL、FEATURES、EMBED_CACHE、LOCAL 等沿用上轮。新增 OLD2122 指向上一轮私有运行根目录。O 使用独立实验盘目录，旧资产只读。首次启动时从仓库根目录设置。

```bash
export R="$PWD"
export PYTHONPATH="$R${PYTHONPATH:+:$PYTHONPATH}"
export PLAN="$R/research/compatibility/p23_24"
export OUT="$PLAN/results"
mkdir -p "$O/plan" "$OUT/scripts"
cp "$PLAN"/design/*.csv "$O/plan/"
```

适配 p21_22/results/scripts 和 p19_20/results/scripts 到本轮 results/scripts。实现 run.sh all 和按阶段恢复，实际执行 `bash "$OUT/scripts/run.sh" all`。持续运行到所有可执行任务结束。授权范围内并行。P24 独立于 P23 的成绩，可优先训练前缀释放采集队列。任何技术阻塞记录受影响 ID 和原因，其余独立任务继续。不得只提交代码或排队。

| 表 | 使用方法 |
|---|---|
| heads.csv | 56 个 head，其中 31 个直接读取旧权重。source=OLD1920、OLD2122、new 分别读取相应旧根目录或 O 的 train/<run>/<step>.pt |
| train.csv | P23 15 条旧前缀续训，P24start 2 个新前缀，P24 8 条新前缀续训。steps 是绝对终点。最多 3,880 个新更新步 |
| sources.csv | P23 唯一允许追加提取的训练来源，全是上轮 Capture 的私有缓存，不新增仿真 |
| capture.csv | 只含 P24 两种新抽样的门控，实际调用已在 episodes.csv 内 |
| episodes.csv | 唯一仿真队列，Mechanism 130、Risk 34、Repeat 48、Capture 4，最多 216 次。Repeat 指新顺序的预定复现 |
| dense.csv、fm4.csv | 新快照的固定观测，旧头仅引用。保留原 keep.csv 的 48 个输入和 retain.csv 的 K 池 |

修改旧 jobs.spec、checkpoint、依赖、调度、导出逻辑以支持本轮 source、训练 stage 与评测 stage。以 run 去重训练，以 head 解析推理权重，以 job 调度仿真。不要沿用旧调度器硬编码的阶段列表。训练前缀和新闭环采集的依赖不能互相等待。

## 2　训练状态与样本

- P23 全部恢复 OLD1920/train/<init_run>/100.pt 和 state_100_rank{rank}.pt。P24start 从原 RC102 初始化，存 100.pt、两个 rank 的完整 state_100 和进度。P24 从 O/train/<init_run>/ 恢复本轮同顺序的 B100 状态。按原 [train.py](../p21_22/results/scripts/train.py) 恢复 FP32 master、发布参数、AdamW、时钟和随机流。已有本轮进度则从相应 run 自己的最近状态恢复。缺状态时记 blocked，不以仅权重重启优化器代替。
- [slots.py](slots.py) 已定义目标位置、样本键、屏蔽和随机分组。fresh 完整重现该种子从 1 到 260 的抽样，再截取各自区段。生成时传入旧缓存 book、ts、learn.entries、rows('retain')。选择由训练采集给出，见下一节。

```python
from research.compatibility.p23_24.slots import materialize, anchor, sampling_seeds
seq = materialize(job, book, ts, learn.entries, rows('retain'), selection)
first = int(job['init_step']) + 1
i = (k - first) * 8 + rank * 4
ss = seq[i:i+4]
```

- P23 旧槽从 p19_20/results 的已存表读取。P24start 只运行 1–100，P23/P24 只运行 101–260。每行重新按最终 row 获取完整样本、n、上下文、alpha、base、特征与真实掩码。保留 original_row、active、sample_role、监督来源。原 train.py 中学习率改为 `learn.rate(k,cfg)*float(job['lr_scale'])`，只对 Slow 生效，仍按原 3,000 步时钟，禁止重启 warmup。其他配方和 P21–P22 一致。
- 预先按同组和 rank 计算可用样本最大长度，P24start 用完整原始 260 步模板计算 padding，后段每组在训练采集完成后统一纳入可用新增样本。保留实际 pad_length 和有效 n。每步每 rank 四槽、全球分母 8，所有位置先前向再按 active 屏蔽，不补齐监督。BF16 计算、FP32 master、全局裁剪 1、cap=0、原 seed+1009*k+1000003*rank 和 denoising_ids(4,k) 保持。每 10 步落可恢复进度，保留终点及 rank 状态。按缓存键共享特征，可分页。
- Half 和 Blend 使用完全相同的专家保留位置，另一半 Half 权重归零、Blend 取十个 Span 样本。D2 的 NoPre/LivePre 只改 24 个 133 帧原前序槽。Uniform31 是 c031 的十个专家时点等概率，不是旧 U 的 c152 重采样。不要额外乘概率。

## 3　P23 只复用上轮训练采集

[上次实际捕获](../p21_22/results/scripts/predict456.py) 在每次 Capture 保存了逐帧 encoded/<frame>.pt。[上次门控与上下文](../p21_22/results/scripts/gates.py) 提供训练行构造逻辑。本轮禁止从 Early、Endpoint、Swap、Repeat、Risk、Mechanism 等评测提取任何训练输入。

1. 需要旧 Span 的 Blend、NoPre、LivePre 读取 OLD2122/capture/<capture_id>/gate.json 的 selection，复用 OLD2122/live 下已有行和配套张量。按本轮 key 建只读映射或在 O 新目录准备独立缓存。不得修改原行。
2. 按 sources.csv 的 source_job 从 OLD2122/native/<source_job>/<实际已评分尝试>/ 读取 ticks.jsonl 和对应 encoded/<f>.pt，沿用当次原生学生的 kv、blocks、vs、native、feat、pos、n、t0。D3 的 _ok、_fail 分别使用各自指定的真实训练采集。两者帧号都是 8、13、18、23、28、33、38、43、48、53。置为不同键 live_<id>@<f>，不得复用另一条轨迹的上下文。D2 的 133 帧只为 LivePre 补取，和原 Span 同一个采集。旧材料不可用时只阻塞相应分支，不为旧顺序重采、不借评测数据。
3. 五拍上下文按原 gates.process 的 pre.position[:2]、heading、speed、controller_pre、action 和 control.target_speed_mps 构造。通过 response_rows 使用学生自身 native、feat、state 和该五拍 ctx，repair=False、mass=1，得到 alpha 和 base，role=retain。训练按原缓存 keep 分支 `C+0.55*V+0.45*D+0.05*P`。保留参考为当次 100 步学生，原 K 继续参考 RC102。FirstFail 只提供早段行为保留，不使用终止动作或失败标签。只保存来源和原始观测，不生成研究结论。

## 4　P24 固定训练采集

只对 1222246、1222247 的 B100 在 c080 各采集两次，mode=capture。保持上轮原生服务和前向 hooks，全程实际驾驶，收集全部有效查询，必须产生官方评测记录。这四次采集的动作偏移均为零。以本轮 Capture 的 rep、success、goal、contacts、fallback、valid_frames、status、job 调用旧 anchor(capture,trials)；按 rep 取第一个严格成功且原十时点有五拍控制的轨迹。使用 selection['span'] 生成十行整场时点，方法同上一节。门控只作为训练流程，不做统计。

同一顺序两次正常评分均未合格时，Span 和 Blend 都按方案引用 Peers，不额外训练和仿真。通过 source_job、source_head、source_run、capture_id、gate 与 reason 标明引用，不能冒充新重置。别名复用时必须匹配 case、seed、action_offset 和 rep。**Repeat 的三个搭档未排 Peers**，若出现回退，对应场景只执行一次真实 Peers 权重，并由另一个别名引用这一行，在原队列内完成。技术故障或采集回退记录 blocked，不能当作正常未触发。

## 5　只改变动作生成噪声

沿用旧 predict456.native_predict，在原生调用时传入当前 episode。不要把新偏移写入 NAVSAFE_EVAL_SEED。仍为全局种子 frame，独立动作 generator 使用 frame+action_offset。

```python
general_seed, action_seed = sampling_seeds(episode, d['frame'])
torch.manual_seed(general_seed)
diffusion_kwargs = dict(inference_step=10,
    generator=torch.Generator(device='cuda').manual_seed(action_seed))
```

将上式传给原 sample_trajectories_from_data，其余采样参数不变。原始查询写出 general_seed、action_seed 和 action_offset。0 是原设置，11003、22007 是两条新动作噪声流。只用单轨迹原生十步，仿真与文本随机流不变。每次独立重置第 0 帧加载 head，0/5 帧预热、8 帧首控、10 Hz、5 帧重规划、LQR、半反应交通。不换头、不引入专家。按 block 尽量同一 lane，按 position 串行，不同块并行。

dense 继续原固定专家行、十相位；FM4 继续原 keep.csv、62001–62004 四动作噪声。只对表中任务保存原始量。不能把自主闭环的新偏移应用到 FM4。不要补测旧任务。

## 6　提交

在 research/compatibility/p23_24/results/ 中保留 scripts、plan、实际参数和引用映射；P23、P24start、P24 的 slots、steps、initializations、checkpoints 元数据、dense、fm4；Capture、Mechanism、Risk、Repeat 的 episodes.csv、dispatch.csv、queries、ticks、events，另有训练采集门控、时点与来源记录、技术状态 status.csv 和原始资源耗时。按 job、head、run、step、seed、action_offset 建立对应。脱敏、gzip 分片沿用上轮。权重、优化器、图像、传感器请求、私有路径、凭据和特征缓存留在服务器。

完成后只提交并 push 到 main 的本轮 p23_24/results/ 相关代码及脱敏原始记录，不覆盖其他改动、不强推。只回复实际执行阶段、提交链接、结果目录和技术阻塞。
