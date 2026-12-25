# 服务器 Codex 执行单　P4、P5、P6 全部运行

只实现运行代码、执行实验、将本轮代码与脱敏原始记录 commit 并 push。不要分析数据、汇总效果、比较方法、画图或撰写报告。不计算或核对哈希，不生成校验清单，不做文件校验、完整性审计、测试套件或事后复验。不调用旧流程中的验证器。直接使用已有资产和运行状态，遇到真实运行错误再处理。正常的训练、模型加载、原生指标输出、授权和 GPU 调度沿用服务器环境。

## 1　开始

同步 IDayday/alpamayo-2-Edge---RL 的 main。保留本地未提交工作，如有冲突用独立 worktree。先读[方案](README.md)的实验定义。只执行本单，旧轮次的 SERVER_TASK、workflow.sh、assets.py、partitions.py、publish.py、verify.py 及旧命令链不作为入口。不要改动已有的训练目录或旧结果。

在计算盘为本轮设独立的绝对路径 O，把上次 P1–P3 私有实验目录记为 OLD。以下从仓库根运行，首次新建本轮清单。续跑沿用同一目录和任务状态，不重复生成。

```bash
export R="$PWD"
: "${O:?set O to a new private directory on the experiment volume}"
export PYTHONPATH="$R${PYTHONPATH:+:$PYTHONPATH}"
python3 -m research.compatibility.p456.plan "$O/plan"
```

O 由你自行在服务器原实验盘设置，避免写入仓库或旧目录。不要等待用户提供常规路径。读取 plan/train.csv、dense.csv、keep.csv、episodes.csv、reuse.csv。生成器只列任务，必须接着编写并运行训练、测量、闭环与结果导出代码。

## 2　从服务器已有资产接入

- 从上次的作业记录或环境沿用 Y（A 库）、P（推理运行时）、OFF（NavSafe）、EMBED_CACHE、LOCAL、原生渲染服务和授权设备。读取 OLD/heads/<head>/head.pt 或原记录中的 snapshot，root 由 RC102 原父头加载。优先直接加载已有头，缺失时先用原保存目录和同一头的已有副本。禁止因为缺某个头而重建整个面板。
- 复用 Y/study/main/library.json、tune.json、Y/training/local/design.json、Y/features、历史暂存缓存、learn.py、tracker.py。沿用原始 Y/reports/root/rows.json 排序后的键，从 1 开始生成 ts 映射 cNNN → token。以 book["groups"][ts[case]][idx] 取 0 基分支。缓存按原 name 读取，缺失仅按需补读单条。不要重做 P1、P2、P3、Stage 1 或 Stage 1.5。
- 旧模块包含顶层初始化和固定目录。不要整模块导入旧的启动链。按需提取 [pilot.py](../results/scripts/pilot.py) 的行映射、[observe.py](../results/scripts/observe.py) 的 splitloss/details、[fit.py](../results/scripts/fit.py) 的训练计算部分。新建独立适配器，用头名和 job 管理运行。不做实验文件锁定、摘要或验证任务。保留服务器授权、设备互斥、STOP/PAUSE 及正常的停止处理。
- 只需将新代码和本轮小型原始输出放到 research/compatibility/p456/results/。私有模型、图像、完整特征和绝对路径留在服务器。多个任务可以并发，独立分配服务、端口、GPU 和任务目录。以已有作业状态续跑，不重复已完成任务。

## 3　实现接口

下面是仓库已提供的 Python 接口。book、ts、learn、tune 由服务器适配，tune 以 (owner, name) 索引。

```python
from research.compatibility.p456.plan import build
from research.compatibility.p456.slots import materialize, original
from research.compatibility.p456.runtime import panel, load_before_query

jobs = build()  # 或直接读取已生成的五张 CSV

# train_job 是 train.csv 的一行。按顺序切成每步 8 槽，每 rank 4 槽。
rows = materialize(train_job, book, ts, learn.entries)

# dense_job 是 dense.csv 的一行。可按帧、分支打包复用输入。
for meta, sample in panel(dense_job, jobs["keep"], book, ts, tune):
    for k in map(int, dense_job["phases"].split()):
        ids = learn.denoising_ids(4, k)
        # 在此连接真实 expert 前向，逐样本记录。不要把占位代码当成完成。

# 当前独立 episode 的每次原生查询，在原 predict(m, d) 之前调用。
name = load_before_query(episode, d["frame"])
if name is not None:
    m.expert.load_state_dict(head_state(name))
result = old_predict(m, d)
```

- **训练**。P5、P6 的 16 个新头各重新从 root 和空 AdamW 状态开始。沿用 [A 轮 native_fit](../../recipe.json) 和原训练器。冻结 VLM，训练动作专家第 23–27 层、norm 与输出投影，FP32 主参数。双卡全局 8 槽，原 5 修正 + 3 保留，先逐行乘 active 再按全局 8 求均值。缺席槽仍前向，不能删除或挪给另一场。原 tracking、preserve=1、ns=4、cap=0；按 k=1…100 调用原去噪与学习率函数，峰值 8e-6、预热 80、原调度总长 3000、全局裁剪 1。不要把总日程改为 100。不要从 P2 预热头续训。
- **抽样**。materialize 已按 k,rank,slot 数值顺序返回原 fit 风格行，row 为 branch@frame，sample 是前序、后缀或保留角色。用原 learn.entries 和 book["keep"] 建立行查找表，取对应训练样本、ctx、alpha、base。old quantile 字段只作为原抽样数字使用。P5 旧头只引用。若四个共用的 wide1 B/Bp 单训头之一确实缺失且无副本，仅用 original(old_head_name) 在新目录补该头，记录来源与原头名，不能替换旧档案。
- **缓存测量**。按 dense.csv 的 step 运行，root 的 0 表示本轮新训练之前。用原父缓存 K=1，记录相位 0–9 的逐帧原始值，分块前向。训练中途测量须保存并恢复模型模式和随机流。0 步数据直接按分支引用 root。原 30 个头只补终点。
- **闭环**。参考 [resident15.py](../../h2h3/stage15/results/scripts/resident15.py) 的原生预测接入位置和 [edge_adapter.py](../results/scripts/edge_adapter.py) 的控制前记录方式，另写轻量适配器。第 0 帧装入本回合 initial_head，0、5 预热，第 8 帧首控，0.1 秒步进，之后每五帧重规划，原生十步采样、单轨迹、seed 0、帧噪声种子按原帧号、LQR、半反应交通。root148 只在 148 帧调用预测前切换动作头。每个回合独立，切换不能重建环境、调用专家或改变交通响应。保留原生模拟器直接输出的指标，不额外运行文件验证器。
- **记录**。按原生输入记录 0、5、8 和可达的 143、148 帧控制前自车与控制器状态、输入来源、历史窗口、实际头、噪声种子和切换时刻。保留重规划原始命令、实际执行动作、速度、原生可直接读取的横向误差和边界余量，取不到的留空。完整视觉观测、生成 token、噪声及交通状态等私有数据留本机，使用匿名任务 ID 定位。不比较输入或计算跨回合差值。

## 4　执行顺序

1. P4 先复用 root 和 30 个历史头做完整后缀与 48 个保留帧的相位测量，同时安排 P4 的 26 个原生回合。首选同节点、同渲染配置。无父前缀快照时重放至 148 帧再切换。
2. P5 训练 6 个新头并记录半程与终点，按 episodes.csv 再跑 16 个回合。reuse.csv 的四行直接引用 P4 这次的 full 回合，不能把 root148 或上次 P3 回合混作本次 full。
3. P6 无需等待对 P4/P5 结果的判断。补 root 在三条新分支的完整相位读数，跑 10 个训练头及其半程、终点读数，执行 24 个原生回合。所有训练组和评测都已固定，不因成败调整。P4、P5 某项缺失不阻塞独立的 P6。
4. 只处理实际出现的运行故障。模型不可用、前缀提前终止、启动失败或模拟器回退均保留状态，不将失败记为成功、不按成绩重跑。优先复用完成任务，能恢复的从中断处继续。跟踪到可执行任务结束，不能只生成清单或提交后台作业。

## 5　提交

| 目录 | 交付内容 |
|---|---|
| results/scripts/ | 实际运行的脱敏适配器、训练/离线/闭环入口、启动命令、参数 |
| results/plan/ | 本轮五张任务表、实际使用的头名和复用来源 |
| results/P4/、P5/、P6/ | 按阶段保存 dense.jsonl.gz、episodes.csv、queries.jsonl.gz、ticks.jsonl.gz、events.jsonl.gz，训练阶段另存逐槽 slots.csv.gz、逐步 steps.jsonl.gz 和检查点名称索引 |
| results/status.csv | job 或 head、stage、模式、进度、开始结束时间、设备数、来源、完成或运行错误 |

dense 保留 stage/head/step/branch/row/frame/role/prob/phase/ids、alpha、valid、loss 和 C,D,V,I,P、cmd、speed、target、target_speed。训练记录含 run、seed、step、rank/slot 映射、active、denom、rate、gnorm、clip、update 和各槽原始值。episodes 保留原 job、case、训练顺序、模式、实际切点、success、goal、DS、route、contacts、attributed、termination、terminal_frame、fallback、运行状态。按需分片压缩，原始数值不汇总。

只暂存本轮新增的代码、命令和匿名原始实验记录。正常 commit、push 到同一仓库，若 main 受保护或分叉则推独立结果分支，不强推。不要提交权重、私有输入、凭据、校验文件、分析脚本、图表或结论。最终只回分支、commit 链接、结果目录链接和未能执行的技术阻塞。
