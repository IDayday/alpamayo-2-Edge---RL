# 服务器端 Codex 执行单

在 `IDayday/alpamayo-2-Edge---RL` 的 main 上实现代码、运行 P10、P11a、P11b、P11c、P12a，等待作业结束，提交并推送脱敏的实现、实际执行表及逐条原始结果。研究判断留给用户。按[实验定义](README.md)、[选择器定义](P12.md)和 [design](design/) 执行。本轮不启动 P12b、额外种子、3,000 步训练、280 场全评或新候选搜索。

**执行边界**　不做数据分析、不算汇总成功率、不做方法比较、排名、显著性、图表、报告或结论。允许模拟器的原生指标、训练必需的 loss 和 P12a 选择器内的前向求解。不要计算或核验哈希、校验文件、生成校验清单、做完整性审计、跑测试套件、前置核验或事后复验。不要运行旧版校验脚本。原有服务器权限、设备分配、作业锁、STOP/PAUSE、正常异常处理和断点恢复保持有效。

## 1　工作目录和入口

同步 main，保留用户未提交的修改，必要时用独立 worktree。复用原服务器的环境、镜像、授权设备、渲染器和私有目录。使用以下约定，O 必须是本轮新私有目录，断点续跑时沿用同一 O。旧资产只读。

```bash
export R="$PWD"
export PYTHONPATH="$R${PYTHONPATH:+:$PYTHONPATH}"
export PLAN="$R/research/compatibility/p10_12"
export OUT="$PLAN/results"
mkdir -p "$O/plan" "$OUT/scripts"
python3 -m research.compatibility.p10_12.plan "$O/plan"
```

已提交的 design 也可直接作为输入，两种来源选一种即可。新建 `results/scripts/run.sh` 和所需适配器，提供 `p10`、`p11a`、`p11b`、`p11c`、`p12a`、`export`、`all` 模式。实现后从仓库根执行 `bash "$OUT/scripts/run.sh" all`。all 包含五个阶段与导出。实际监控至正常终止或明确技术阻塞。若某个作业因缺缓存、服务故障等无法运行，仅标记相关作业和依赖，继续其他可执行项，不能因实验得分或某一组故障停止整轮。

### 权重与缓存

| 私有目录 | 直接沿用的内容 |
|---|---|
| OLD | `A/root.json` 的 snapshot 是 RC102，`heads/<head>/head.pt` 是 wide1 系列 P3 头 |
| OLD456 | `train/<head>/100.pt` 为 P5 联合头，`native/n025/<运行目录>/results/plan_records.json` 为补项前缀，历史 dense 直接引用 |
| OLD789 | `train/<head>/100.pt` 为 P8 头，`overlay.json`、`features/`、`matrix/`、`proposers/`、`sensors/` 和原 P8/P9 观测均只读 |
| Y | `reports/root/rows.json` 排序从 1 建 cNNN，`study/main/{library.json,tune.json,Q192.pt,proxy.pt}`、`training/local/design.json`、`features`、learn、tracker |
| H、H15 | 旧固定输入与可直接复用的噪声样本。保留原 P、OFF、NAV_ENV、WE_MODEL、EMBED_CACHE、LOCAL、FEATURES 与设备授权环境 |
| O | 本轮私有输出。新头用 `train/<head>/{50.pt,100.pt,resume.pt}`，与旧目录隔离 |

按原作业记录定位，不要求用户提供已经在机器上的路径。优先用原快照和其已有归档。缺个别 mix 特征时仅从已有同一轨迹的真实观测局部补编码。旧头不能取得则标 missing_checkpoint，缺实际观测则标 missing_input。禁止整库重算、重训旧头、用其他头代替或伪造缺项。

### 改接口时需处理的细节

取 [P789 已运行代码](../p789/results/scripts/) 中需要的函数，在本轮目录适配。旧入口含固定阶段、路径和旧任务列表，不整套调用旧 run、recover、relocate、export 或预检流程。

- `jobs.py` 按上表分派。旧 `source()` 会把 p11 误归 P3，原 p8 也会被指向新 O。显式支持 root、wide1、p5、p8、p11a/b/c。新头仅在 P11 表中发训练作业。历史 [history.csv](design/history.csv) 和 [joint_matrix.csv](design/joint_matrix.csv) 为引用关系，不发任务。
- `cache.py`、`train.py` 原来只在 p8 模式加载当前 O 的 overlay。改用 OLD789 的 overlay，必要时取 `OLD789/features/<branch>/branch.json`。沿用记录中实际 name、owner、alpha、base、prob、ctx 和 n。148 共享旧输入，153 可能为 `mix_n038/153` 或 `mix_n036/153`，后续用完整分支目录。不要猜测相机或把别支的后续观测拼接过来。所有 mix 分支对应的 B 场景均为 c065，不能从 mix 名按连字符取场景。
- `native.py` 原阶段白名单、队列、输出路径及 `predict456.py` 的加载需适配。`fm4.py` 改从本轮 fm4 清单取头，不遍历所有旧 AB。`dense.py` 读本轮 p11_dense，禁止调用旧 layout 自动扩表。`trunk.py` 的 P7 模式原本靠字符串判断，补项应走 P7 学生前缀逻辑，输出标 P10，不能走 P8 的 n001 父前缀。
- 按 job 和 head 的既有完成状态跳过已完成项。使用原锁、租约与调度，不能用盲等循环等待已阻塞的上游。恢复时沿用原训练 RNG 和优化器，只恢复受阻项。自然碰撞、提前终止、低分都是有效观测。

## 2　调度顺序

1. **P10** 加载 [6 个旧头](design/p10_heads.csv)，按 [36 条 full](design/p10_episodes.csv) 轮换。按 block、position 执行，明确记录渲染组和实际启动顺序。另给两个 P5 ABp 头补 FM4。按 [p10_patch](design/p10_patch.csv) 处理 n025 的 3 条续程。补项优先 CPU 快照或缓存 selected_ego 驱动，不能恢复时才从帧 0 原生重放同一头。逐步维护控制器、交通、DriveRL 历史。切点前终止记 prefix_ended。绝对 188 转 P，实际交接前后的状态与事件逐条保留。无需重跑 P7。
2. **P11a → P11b → P11c** 按 [训练清单](design/p11_heads.csv) 的 stage 和 seed 分派 2、6、4 个头，分别 200、600、400 步。同一头只训练一次。可在 P10 运行时开启训练，头到 50/100 步即排对应 [dense](design/p11_dense.csv)，到 100 步排 [full](design/p11_episodes.csv) 和相应 FM4。仅一张表驱动每项工作，不能将 P11b 的 B 单训按搭档重跑。保留同一批次和独立重置标记。
3. **P12a** 可并行使用 CPU。按 [P12.md](P12.md) 第一部分完成 48 项分配的各规则前向及选择。只读旧候选与代理缓存，不读任何新训练结局。保存全部候选分数、分配、预算和选择状态，无新头、无模拟。不得由分配结果追加实验。
4. 并行时避免旧脚本在同一端口加载不同模型。逐阶段导出，完成前不删除私有断点、权重和轨迹。若端口、缓存、资源确实阻塞，记录简短技术原因及原 job，不把未执行记录填成失败分数。

## 3　训练与评测固定参数

```python
from research.compatibility.p10_12.slots import materialize
slots = materialize(job, book, ts, learn.entries, overlay)
```

- 复用 [P8 槽位](../p789/slots.py) 和 P3 wide1 表中已存的分位，不生成新抽样序列。每个新头独立从 RC102 和空 AdamW 开始。冻结 VLM 与前 23 层，只调动作专家 23–27 层、norm、输出投影。FP32 主参数、零权重衰减、全局裁剪 1。原 `learn.rate(k,cfg)` 总长 3000、预热 80、峰值 8e−6，本轮 k=1…100。沿用 [config.json](../p456/results/scripts/config.json) 原 tracking 损失，preserve=1、ns=4、cap=0。
- 双 rank 各 4 槽，全局 5 修复 + 3 保留。保留原 k、slot、rank、噪声、掩码、前向顺序和每槽质量。inactive 仍前向、乘零，分母恒为 8。P11b B-only 的 A 为 c242-7 零权占位。P11c 根据 `control_head` 沿用相应旧头各 rank 的 padding、输入与日程。其余头同顺序共用可以容纳全部所需行和探针的 padding，保留 n 掩码。若旧 padding 无法取得，记录实际值及来源。P11c 只允许 [slots.py](slots.py) 的指定掩码，不在数据加载或评测端删帧。50、100 步保存私有权重及恢复状态。
- dense 使用固定父缓存 K=1，按 0…9 全相位执行 `learn.denoising_ids(4,phase)`。每个新头两次快照测激活分支及 [48 个位置](design/keep.csv)，另测 root 的 Mix-R 分支一次。已有 root、P3/P5/P8 对应读数直接引用。分支读取先用 overlay，再用原库。不要因训练掩码删除 dense 的 @193。
- [fm4.csv](design/fm4.csv) 指定的 12 个联合头在同一 48 个保留位置测动作初始噪声 62001–62004，原生十步。固定相同图像、文本、生成前缀和有效掩码，仅改变动作初始噪声。同一帧内共用前缀。root 引用 [P9 的原始行](../p789/results/P9/fm4.jsonl.gz)，#14、Mix-S 等已有读数引用 [P8](../p789/results/P8/fm4.jsonl.gz)，不重复采样。
- 自主 full 沿用 P8，0、5 帧预热，8 帧首控，0.1 秒一步，每 5 帧重规划，eval_seed=0、原帧号噪声、单轨迹、原生十步、LQR、半反应交通。各次独立重置，不换头、不让专家接管、不在线纠正或重排。自主 full 与专家续程分开输出。

## 4　交付和推送

仅提交本次相关实现与脱敏的运行记录，集中在 `research/compatibility/p10_12/results/`。可按阶段分批 commit 和 push 到 main，保留他人修改，不强推。不要上传模型权重、优化器、特征、传感器图像、私有令牌、服务器绝对路径或凭据。大表可用分片的 csv.gz 或 jsonl.gz。按原匿名 case、drive、head、job 关联。

| 目录 | 保留的内容 |
|---|---|
| `scripts/`、`plan/` | 可再次启动的实现、参数、实际任务表、控制头、历史来源引用、运行批次、方法与分配映射 |
| `P10/` | 36 条自主评测的回合与逐时刻记录，FM4，独立 patch 子目录下的切点、前缀来源、交接、actor、ticks、计划、事件和终止 |
| `P11a/`、`P11b/`、`P11c/` | 按头保存 slots、原 active、mask193、pad_length、训练逐步 loss/学习率/梯度范数/裁剪/更新量/去噪位置、快照编号、dense、fm4、自主评测 |
| `P12a/` | branches、budgets、selector_rows、choices、retain 表 |
| `status.csv` | stage、job、head、case、seed、rep、block、mode、source、state、progress、简短阻塞原因、开始/结束时间，适用字段按实际填 |

full 的记录至少含逐回合官方 metrics、breakdown、终止原因、有效 tick、回退、接触与事件，并保留可用的逐帧查询、命令、轨迹、速度、控制和状态。dense、FM4 记录逐输入原始数值与有效掩码。历史记录写来源即可，不重复上传。沿用 P789 导出允许的匿名字段，跳过任何摘要、校验或统计代码。

最后仅回复已执行阶段、代码和原始结果的 GitHub 链接、实际阻塞项及其技术原因。无需额外数据分析、进展报告或建议。
