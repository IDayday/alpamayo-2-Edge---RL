# 服务器执行单　P19a、P19b、P20a–c

仓库 `IDayday/alpamayo-2-Edge---RL`，main。[方案](README.md) · [输入队列](design/) · [抽样代码](slots.py)

只负责实现、运行、导出脱敏原始数据、提交和推送。不要做数据分析、统计胜率、对比方法、画图、写研究报告、决定扩试。不要运行 `observations.py`。不计算或核验哈希、不校验文件、不执行完整性审计、校验清单、预检、测试套件或额外复验。不要因闭环失败重跑或换权重。保留服务器设备授权、任务锁、资源上限、STOP/PAUSE、断点续跑和技术错误处理。

## 1　目录与调度

同步 main，保留其他改动。复用上轮 [P17–P18 脚本](../p17_18/results/scripts/)、容器、NavSafe、推理服务、训练缓存。沿用旧 R、Y、P、H、OLD、OLD456、OLD789、OLD1012、OLD1314、OLD1516、OFF、WE_MODEL、FEATURES、EMBED_CACHE、LOCAL 等运行依赖。令 OLD1718 指向 P17–P18 的私有输出，O 使用独立的本轮实验目录，旧资产只读。

首次准备执行下列命令。O 在实验盘上预先设置。重启沿用已有作业目录与状态。

```bash
export R="$PWD"
export PYTHONPATH="$R${PYTHONPATH:+:$PYTHONPATH}"
export PLAN="$R/research/compatibility/p19_20"
export OUT="$PLAN/results"
mkdir -p "$O/plan" "$OUT/scripts"
cp "$PLAN"/design/*.csv "$O/plan/"
```

在 `results/scripts/` 下实现 `run.sh`，提供 p19a、p19b、p20a、p20b、p20c、export、all。实际运行 `bash "$OUT/scripts/run.sh" all`，按授权并行，持续监控到所有可执行项结束。不能只提交脚本或只排队。只适配旧运行函数，不执行旧工作流。无须重新生成已提交的计划。

| 表 | 使用方法 |
|---|---|
| train.csv | 22 个唯一训练 run。4×100 加 18×260，共 5,080 个优化步。每行只从 RC102 初始化一次 |
| heads.csv | 评测 head 到 run、step、source 的映射。100 和 260 共用训练路径。不要从 head 字符串猜目录 |
| episodes.csv | 唯一仿真清单。P19a 40、P19b 48、P20a 80、P20b 48、P20c 48，共 264 次真实 full |
| retain.csv、keep.csv | 原 17 场 K 训练池与 48 个 FM4 固定输入。各自保留原用途 |
| dense.csv、fm4.csv | 只在所列快照作原始观测。观测不可影响训练或增减任务 |
| sentinels.csv | 两组保留场标识，实际调用已包含于 episodes.csv |

`jobs.py` 的 spec、checkpoint、state、控制器与导出脚本都要支持多快照。训练按 `run` 去重，评测按 `head` 和 `job`。source=P17b 的 6 个旧头直接取 `OLD1718/train/<run>/100.pt` 或同一次旧作业归档。source=new 取 `O/train/<run>/<step>.pt`。RC102 取 `OLD/A/root.json` 中 snapshot。旧头缺失时记 blocked，不新增训练替代。不要复用旧的自主回合替代本轮同批对照。P20a 的 A/B/Z 及 P20c 所有头都来自 P19b，按映射读取，不能按评测阶段限制权重来源。

## 2　训练槽位

适配上轮 cache.py、train.py，去掉 L/G 试训和 U 额外前向。按 CSV 字符串读取任务，示例接口如下。

```python
from research.compatibility.p19_20.slots import materialize, panel_names, target
slots = materialize(job, book, ts, learn.entries, rows("retain"))
```

- P19a 使用 P17b 的两个已存槽位序列。`crossed` 已按位置拼成最终的 `row`，不再调用上轮 weights 或 row_alt。XA 与 XB 采用宿主种子、步号、padding、rank、属性和原训练时钟，改变的只是 c152 的完整样本序列。不重新采样，不从 P17b 头继续训练。
- P19b/P20 使用 44、45 两份新抽样。`fresh` 已经指定位置、before、采样、分支和 active。同一组、同一 seed 使用共同的逐 rank padding。先由同一 padding_group 所需的真实样本取长度上限，包括 D2 的 EA、EB。保留真实有效长度 n。某个程序不可用时只排除受阻项。使用原 `sample(row)`、`bank`、特征和 KV 缓存。显存不足时可按原始 k、rank、slot 分页加载，不改批量与样本。每步各 rank 的主要前向均为 4 槽。
- P20a 用 `target(job,book,ts)` 按 #14 与 #12 所属原程序，在 c152 第 38 帧的旧候选中分别取一条。记录实际匿名编号、入口和程序名。不得直接把第 63 帧的轨迹提前复制，不得换成其他程序。缺少同程序 canonical 分支时标明受影响项的技术原因，继续其他项。P20b 的 SA/SB 只激活 c080 和 K。Z 只屏蔽 c152，其他三场与 K 保留。被屏蔽槽仍前向。
- 输出实际 slots，保留 k、rank、slot、row、sample、position、active、phase、padding、来源步、移植索引或抽样数。选择的实际样本就是 `row`，每个槽前向一次。每步每 rank 使用 `(loss * active).sum() / 4`，梯度 all_reduce sum 后乘 0.5，全局分母固定 8，裁剪 1，一次更新。所有项保持原生 tracking、alpha、preserve、cap=0，冻结 VLM 与前 23 层，更新动作专家 23–27、norm、action_out_proj，FP32 Master、空 AdamW、零权重衰减。
- 按 P17b 的 step 随机流 `seed + 1009*k + 1000003*rank`，Python、NumPy、Torch 同步设种。去噪用 `learn.denoising_ids(4,k)`。`learn.rate(k,cfg)` 沿用原峰值 8e−6、warm=80、总日程 3000，走原始前 100 或 260 步，不能缩短总日程来重算学习率。续跑恢复两 rank 的 RNG、master、优化器矩和步号。第 100、260 步按相应总步数保存完整的原生权重，100→260 中途不重置。旧训练器的 `range(...,101)`、100 步 done 判定和默认 100.pt 指针要按表修改。任务日志带 run、k、逐槽 C/D/V/I/P、loss、学习率、裁剪、梯度范数、更新量、随机流与时间。
- 不训练 G、L、U，不增加任何搜索、虚拟学生、完整 3,000 步、P12b 或按成绩触发的补充任务。

## 3　固定观测和自主评测

dense 按快照和 bank 调用 `panel_names(bank,book,ts)` 获取分支，`branches=" ".join(names)`。沿用原 panel、splitloss 和十相位，保存各帧每相位的原值。D2early 增加可用的 38 帧分支。FM4 按表中的 head 和实际 step 读取，不把两个快照混到同一文件键。复用同一视觉、文本输入，原生十步，仅固定动作噪声 62001–62004。分批轮换头，复用前缀。P17b 原观测和 P9 的 root 只引用，不新增模拟或跨头指标。

按 episodes.csv 的 block 分配同一 worker、lane、渲染配置，position 顺序串行，独立重置。相同组、场景、rep 的不同训练顺序与快照尽量使用同一设备。第二个 rep 已倒序。不同 block 可并行。P20a 的 260 步五头同一块执行，P19b 不再重复 260 步评测。P20c 仿真不训练。旧服务在 frame 0 按 initial_head 加载本回合指定快照，不能沿用上个回合的头。0、5 帧预热，第 8 帧首控，0.1 秒 tick，5 帧重规划，eval_seed=0、帧号播种、单轨迹、原生十步、LQR、半反应交通。无专家、无换头、无在线筛选。原始保留每次规划、控制、交通事件、接触责任、驶离、终止、官方指标和回退状态。

## 4　提交

所有可执行项跑完。技术阻塞保留对应 ID 和简短原因，其他项继续，避免等待缺失依赖。只推送 `research/compatibility/p19_20/results/` 下的相关实现和脱敏原始记录到 main，可按阶段提交，不强推，不覆盖其他实验。

- `scripts/`、`plan/` 保存实际代码、入口、参数、匿名队列、分支对应关系、旧快照引用与进度。
- `P19a/`、`P19b/`、`P20a/`、`P20b/`、`P20c/` 按实际执行阶段保存 slots、steps、checkpoints 元数据、dense、fm4、episodes.csv、dispatch.csv、queries、ticks、events。通过 head、run、step、job 区分训练和评测来源。
- `status.csv` 和原始计时资源日志保留任务状态。JSONL 按可独立读取的 gzip 分片，每片建议小于 3 MiB。模型、图像、特征缓存、私有路径和凭据留在服务器。

完成后只回复执行阶段、提交链接、结果目录和实际技术阻塞。
