# P17–P18 服务器执行单

仓库 `IDayday/alpamayo-2-Edge---RL`，分支 `main`。按 [方案](README.md)、[输入表](design/) 与 [训练函数](policy.py) 实现、实际执行并推送代码和脱敏原始结果。研究侧的 `observations.py` 和 `observed/` 不参与服务器执行。

**边界**　不做数据分析、跨头比较、胜率汇总、结论、作图或报告。不计算或核验哈希，不校验文件，不做完整性审计、预检、测试套件或复验。算法中 `choose` 的前向决策和记录属于训练必需步骤。禁止根据闭环结果选择任务、调系数、修改顺序、挑快照、补跑低分或提前终止。不开 P12b，不跑虚拟策略、搜索或 3,000 步训练。保留原有授权、任务锁、STOP/PAUSE、资源边界和技术错误处理。

## 1　复用与入口

同步 main，保留现场其他改动。沿用 [P15–P16 服务器脚本](../p15_16/results/scripts/) 的环境、依赖、设备租约、渲染器、原生服务与私有存储。将上一轮私有输出记为 OLD1516，原 P13/P14 为 OLD1314，新 O 使用独立实验目录。保留 Y、OLD、OLD456、OLD789、OLD1012、P、H、NAV_ENV、WE_MODEL、FEATURES、EMBED_CACHE、LOCAL 等现有运行所需环境。仅适配已用函数，不要启动旧工作流。

在仓库根目录操作，O 事先设为该轮任务的持久实验目录。

```bash
export R="$PWD"
export PYTHONPATH="$R${PYTHONPATH:+:$PYTHONPATH}"
export PLAN="$R/research/compatibility/p17_18"
export OUT="$PLAN/results"
mkdir -p "$O/plan" "$OUT/scripts"
cp "$PLAN"/design/*.csv "$O/plan/"
```

首次启动使用上述输入。续跑使用同一 O 和已存状态。实现 `results/scripts/run.sh`，提供 `p17a`、`p17b`、`p18a`、`p18b`、`export`、`all`。实际运行 `bash "$OUT/scripts/run.sh" all`，负责监控到所有可执行任务结束。脚本计划以 committed CSV 为准，无需重新生成。按 stage 过滤对应任务，避免重复执行。不同顺序和头可在授权设备内并行。

| 对象 | 读取与适配 |
|---|---|
| RC102 | `OLD/A/root.json` 的 snapshot，所有新头均从此开始 |
| P14 | `OLD1314/train/<head>/100.pt`，P17a 用 P14b，P18a/b 用 P14a |
| P16b | `OLD1516/train/<head>/100.pt`，仅真实新头，原生推理 |
| 新头 | `O/train/<head>/50.pt` 与 `100.pt`，保留分段恢复状态 |
| 缓存 | P15–16 的 `cache.py`、`Y/study/main/library.json`、`tune.json`、`Y/training/local/design.json`、`Y/features`、原有 KV 和 tracker 缓存 |
| 调度 | `heads.csv` 按 source 找路径，`train.csv` 只列 22 个新头，`episodes.csv` 只列 264 次 full。另有 dense、fm4 的固定输入任务 |

删除本轮入口对 P16a/frozen.json、virtual、旧 mask 及旧阶段列表的依赖。root、joint 等逻辑标识单独处理。旧头优先直接引用，缺失时从同一旧作业归档取，确实缺失标 blocked 并继续其他头，不重新训练。私有训练状态不得覆盖原作业。

## 2　槽位与普通训练

改写 `jobs.py` 的来源解析、`cache.py` 的导入和 `train.py` 的到步逻辑。CSV 读为字符串，接口如下。

```python
from research.compatibility.p17_18.policy import (
    paired_slots, weights, probes, phases, choose,
)
slots = paired_slots(job, rows("order"))
```

1. 使用 `paired_slots` 读取仓库 P14、P16b 原始槽位。按 draw_seed 复用同一批次、rank、原来的 padding 与 K。P17b 才按已有 `order.csv` 重排批次，k 为新步号，原 source_step 只作记录。`row` 是 A 分支，`row_alt` 是 B 分支，两列的 donor 在相同位置。其他源槽和 K 沿用 A。即使训练臂为 B，也从 row_alt 取真正的 donor 样本。不要按作业的 b1…b4 重新抽样。
2. 沿用原双 rank，每个 rank 4 槽。冻结 VLM 和前 23 层，动作专家 23–27、norm、action_out_proj 可训。FP32 Master，初始空 AdamW，零权重衰减，峰值 8e−6、warm 80，仍用原 3,000 步配方的 `learn.rate(k,cfg)` 和 `learn.denoising_ids(4,k)`，只取 1…100。原 tracking、alpha、保留系数 1、ns=4。新头按 job.seed 设 Python、NumPy、Torch、CUDA 随机状态。
3. 每条逻辑行按 `weights(row, trial)` 获得两项权重。分别用各自的 sample、KV、n、ctx、alpha、native 和有效掩码执行 `splitloss`。A、B 直接取相应样本，Z 用 A 前向后 donor 权重置零，U 只对 donor 需要第二项，按 0.5/0.5 混合损失，含 before。每 rank 主批保持 4 槽，U 可对 donor 额外前向。显存不足时先累积加权梯度，再做一次通信、裁剪与更新。共同随机数按 k、rank 固定。额外前向使用独立可恢复 RNG 上下文，不能推进下一步主流。
4. 每个逻辑槽只贡献一次加权损失。每 rank 分母 4，梯度 all_reduce sum 后乘 0.5，全局分母 8，裁剪范数 1，只更新一次并 publish。保存每步每槽原行、候选、两项损失及 C/D/V/I/P、权重、更新量、裁剪、lr、ids 与资源原值。A、B、Z、U 作业连续执行 100 步。P17b 按同一置换重排 A、B、Z。
5. 每个最终学生第 50、100 步保存原生头。P15 旧版 `resume.pt` 只在 rank0 存随机数，本轮每个 rank 自己保存并恢复 CPU 和 CUDA 的状态，不能共用 rank0 随机流。

## 3　L 和 G 的分段实现

每个阶段、组、顺序中的 L 与 G 是两条独立学习路径。每条路径有 10 个块，每块 10 步。不要拿完整的 A、B、U、Z 头做插值，不得从旧 100 步头热启。L 与 G 都试四条路径，均可选 A、U、B，Z 永远只作本块对照。

```python
# 伪代码。train_segment 和 measure_C 由服务器接到原 train / cache 实现。
for block in range(1, 11):
    initial = snapshot_all_ranks()
    ids = phases(block)
    costs = {"root": root_C_for(ids)}
    states = {}
    for trial in ("Z", "A", "U", "B"):
        restore_all_ranks(initial)
        train_segment(job, slots, trial, 10 * block - 9, 10 * block)
        states[trial] = snapshot_all_ranks()
        costs[trial] = measure_C(job, ids)
    pick, scores = choose(job, costs, prob)  # rank 0, broadcast pick
    restore_all_ranks(states[pick])
    save_committed_block(block, pick, scores)
```

- 真实快照包括 FP32 master 副本、对应已发布参数、优化器矩和内部步号、训练模式、时钟以及每 rank RNG。冻结层可以共享。避免 state_dict 别名随下一候选改变。可用内存或临时盘顺序保存。Z 测完可释放。确定选择后释放未选临时权重。续跑从最近已完成块继续，保留已完成试训的记录。路径不同后 L、G 不能交换候选。
- 使用 `probes(job)` 的两条 own 和三条 peers，在原 `panel` 接口只取这五条分支中 role=repair 的全部帧，按帧号升序，保留原 prob。每条分支约 10–13 帧。`prob[d]` 是各帧原始概率列表，单位与旧 dense 一致。C 是 `splitloss` 的 terms 第 0 列，已带 alpha。测量用 eval 和 no_grad、固定 padding、两相位各 `learn.denoising_ids(4,phase)`，按帧对两个 C 取算术平均。保留同一组相位、顺序和输入，测量不改变后续 RNG。不要将总 loss、D 或闭环 DS 填入 costs。
- RC102 的 root C 直接引用 P14a 原始 dense 的 step=0 行，补充分支 c152-12、c080-8 在 P16b 的 dense 里。缓存按 branch、frame、phase 建索引，缺少的输入用 RC102 和相同探针前向补取。同一 job 的 prob 共用，costs[trial][branch] 是相同顺序的 Python 浮点列表。根据 `policy.py` 选路径，不再人工设阈值。选择只读取这五条训练分支，不读取 c108、48 个保留探针、旧自主结果或本轮评测。
- 测量可仅在 rank0 执行，另一个 rank 等待广播。保存原始 probe C、frame、phase、prob、候选、时间、选择器直接返回的 eligible、local、risk、scale 和 pick。每个头 100 个生效更新，L/G 每头累计至多 400 个试训更新，合计全队列至多 4,600 个优化步，不含技术故障恢复。实际计量包括弃用路径。不得只保存胜者的日志。候选运行失败时保留具体技术状态，恢复失败的头不以缺臂降级。

## 4　自主评测与固定观测

- P17a 24 次、P17b 48 次、P18a 104 次、P18b 88 次。按 `episodes.csv` 逐项执行。每个 block 内同一 worker、设备、渲染配置和 lane，严格 position 顺序串行，新进程重置仿真与推理历史。第二次顺序已反转。尽量将每组同场所有训练顺序的 rep1 放在同一设备，rep2 放在另一固定设备，只有一台时也照表完成。块间可以并行。记录匿名设备、lane、顺序、时间、回退。不要把旧成绩填入新回合。
- 使用原生 full，0、5 帧预热，第 8 帧首控，0.1 秒 tick，每 5 帧重规划，eval_seed=0、原帧号种子、单轨迹、原生十步、LQR、半反应交通，无虚拟改动、无专家、无换头。P17a 为 c215 保留 8–43 帧的几何记录，复用上轮 edge_adapter 的 traffic 逻辑并改阶段名。其他场景保存通常的 queries、ticks、接触、驶离、终止与指标。避免大批量导出与研究无关的远处车辆数据。
- 仅对列出的新头，在 step 100 做 `dense.csv` 和 `fm4.csv` 观测。沿用 [旧实现](../p15_16/results/scripts/)，dense 测五分支及 keep，十相位。FM4 按 `keep.csv` 的 48 个输入，动作噪声 62001–62004，固定视觉和文本条件，原生十步。对旧头与 root 仅引用原记录。按阶段过滤头，分批轮换避免显存不足。中间试训不做额外 FM4 或模拟。
- 自然接触、低分、驶离、非责任终止都保留，不能按成绩重跑。技术失败可从原调度位置恢复。无法恢复的任务记录 blocked 与原因，避免无限等待，继续所有可执行任务。

## 5　交付

只提交 `research/compatibility/p17_18/results/` 中相关内容，可分阶段 push 到 main。不强推，不混入其他修改。

- `scripts/` 放实际实现、启动入口和脱敏参数，`plan/` 放执行清单、头引用和实际调度。
- `P17a/`、`P17b/`、`P18a/`、`P18b/` 放 slots、steps、checkpoints 元数据、dense、fm4、episodes.csv、dispatch.csv、queries、ticks 与 events。P18 保存每个 L/G 头的 block_trials、probe_rows、decisions 原始记录。所有分支都带 head、block、trial、step 及是否生效。模型、优化器状态与特征只留私有实验盘。
- `status.csv`、原始资源日志提供任务、设备、起止、进度与技术状态。大 JSONL 按可独立读取的 gzip 分片，单片建议不超过 3 MiB。不提交私有路径、原始图像、模型、凭据或个人标识。

完成后只回复阶段、提交链接、结果目录和实际技术阻塞。
