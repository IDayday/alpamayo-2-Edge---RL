# 服务器执行单｜只实施 C41

仓库 IDayday/alpamayo-2-Edge---RL，main。只实现、实际运行、脱敏提交并 push。本单仅开放原 A 协议 §4 第 2 项所列两次补训和三头全量评测。旧 A 任务已结束，P29–P30 保持暂停，保留已有进度。不要执行其他计划、仓库根 train.sh、研究分析、历史复核、校验文件、核验哈希、额外预检或通知。不得读分选模、排序、解释、统计指标、计算修复与保持、生成结论、按结果加任务。

## 1　入口和预算

保留用户修改，安全快进 origin/main。可用独立工作区。所有本轮实现和可公开结果只写入 research/selection_scope/results/。从原服务器配置继承私有 P、模型与仿真依赖、设备授权、交通与渲染配置、原特征位置和现有资源限制。为本轮使用独立持久 O，重启沿用同一个 O。老配置不得把 O、CODE、PLAN、OUT 写回旧目录。禁止更改任何历史权重和缓存。

先在 results/scripts/ 实现 run.sh，支持 all、resume、export。生成计划后执行到结束。以下从仓库根执行，P、O 已由本机私有环境赋值。

```bash
set -eu
export R="$PWD"
export PLAN="$R/research/selection_scope"
export OUT="$PLAN/results"
export CODE="$OUT/scripts"
export Y_C="${P:?}/rcsd/rc242_1222"
export PYTHONPATH="$R${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "${O:?}/plan" "$CODE"
python3 "$PLAN/plan.py" "$O/plan"
bash "$CODE/run.sh" all
```

[plan.py](plan.py) 无需私有数据，生成 train.csv、heads.csv、episodes.csv。前两表见 [训练](design/train.csv) 与 [端点](design/heads.csv)。队列固定为两次各 3,000 步训练和三个端点各 280 场，共 840 个正式回合。没有顺序 40 重跑、第三个训练、静态前向、重新选轨、额外噪声、重建教师库、P 系列、A 系列或测试集扩展。

## 2　复用 C 轮，分清权重与参考

| 用途 | 只读来源或新输出 |
|---|---|
| 两次训练的共同初始权重 | P/rcsd/rc241_1222/training/j_protected/u03000/head.pt 或该 run 的 result.json 记录的同一 snapshot，优化器全新 |
| C 场景及父参照 | 原 280 场 c001–c280 映射，按历史完整 token 的原排序编号。j_protected_rep 是同权重重评，只用其原映射，不能当成另一个训练头 |
| B，复用 | Y_C/training/u_either2 的原 3,000 步 snapshot，顺序 1222241，直接加载，不重训，不使用 u_either 的权重 |
| J，新训 | 读取 Y_C/training/u_main/design.json 的原 assignment、配方，原选择 joint，写到 O/training/scopeC_41_J |
| P，新训 | 读取 Y_C/training/u_team/design.json 的原 assignment、配方，原选择 axisTeam，写到 O/training/scopeC_41_P |
| 只读 C 输入 | Y_C/study/main 下 library.json、tune.json、已选分支及原 features、父去噪状态、视觉与动作缓存。B 的原分配用 u_either2，原选择 axisEither |

用 C 轮数据自己的 owner 和原采样次序。原设计内没有内嵌分配时直接读取原 study/main/choices/ 下同名已保存分配。禁止重跑选择器。用 [分支表](../results/assignments.csv) 的 C 匿名编号作导出标识。匿名映射沿用原 Native 的完整场景映射，不能按 37 个子集重新编号。权重、分配或必要配方不可用时仅记录受影响任务 blocked，继续无关任务。不得改用 RC102、A 轮特征、临近训练或其他权重。已有权重加载失败不得自行补训。

## 3　训练与运行

- 复用 [已运行的并行与续跑代码](../full_selection/results/scripts/) 和 C 私有原版 learn.py、tail.py、control_training.py。将调度、缓存、训练、推理与导出适配器放在新 CODE 内。旧 A 入口包含 RC102、training/local、cap=0、8 头、固定前向等硬编码，不能直接调用。移除旧预测、固定前向、旧任务依赖和外部通知。使用新 O 的独立环境和租约，C41_B 的 source=Y_C，其余两个 source=O。调度器不能要求 B 的训练状态。
- J、P 除任务名、输出目录和训练顺序改为 1222241 外，沿用各自原 C 轮选定设计、前缀、场景权重、保留项与损失，用原 learn.order 生成同顺序分区。37 场修复、231 场保留，保留原 924 帧及原分支关联前缀。全局 8 个上下文，5 个修复池名额含前缀、3 个保留。每份训练保持原两路数据并行。冻结 VLM 和前 23 层，训练末 5 层、末端归一化和输出投影。十个去噪时点按原训练步轮换取四个。
- 必须沿用 C 轮命令梯度上限 0.2068367600440979 和原作用位置，先限制修正命令项相对动作的梯度，后做参数全局范数裁剪 1，不重新估计。使用原 FP32 主参数、fused AdamW、权重衰减 0、峰值 8e-6、预热 80 步、末 900 步余弦降至 20%。[公式](../ALGORITHM.md)供实现定位，以 C 轮原函数和冻结配置执行。
- 每 500 步原子保存可恢复状态，含主参数、发布参数、优化器、各 rank 随机状态和游标。完成 3,000 步才发布评测权重。充分复用已有多进程调度、常驻模拟器与推理实例、批量读缓存。按环境可用资源并发，保持每个训练的原并行语义。保留真实设备授权、互斥、暂停与恢复机制。
- 三头齐备后按 episodes.csv 派发。每个 block 在同一 lane 按 position 顺序执行，三次都独立重置场景、策略历史和随机状态。不同块可并行。若某头明确阻塞，记录空位后运行其余头。Native、单头全程、单轨迹、原交通相机和 LQR、原生十步采样，10 Hz，0/5 帧预热，8 帧首控，每 5 帧重规划，eval_seed=0，原帧种子惯例，action_offset=0。无换头、接管、打分器、回放和路线或权重替代。
- 只按程序退出状态和持久进度恢复。技术中断保留尝试和错误，从最近已提交训练状态或缺失作业继续。正式终止含碰撞、驶离和失败，不重跑，不因结果改变队列。不启动额外校验任务。

## 4　提交和结束

1. 依次提交并 push 实现和固定队列、训练记录、原生回合与最终状态。仅暂存本轮 results/ 下的脱敏文件。保留上游其他修改，不强推。不要上传权重、缓存、私有路径、环境、密钥、原始 token、图像或设备身份。
2. 提交 scripts/、plan/（训练、端点、回合和原分配的匿名 case、arm、candidate）、training/（配置、实际父权重别名、槽位、训练步、学习率、原始损失、计时、断点与恢复记录）、status.csv、原始技术错误。不要生成对比或排行。
3. native/episodes.csv 沿用 [A 轮列名](../full_selection/results/native/episodes.csv)，含 job、block、position、case、head、arm、train_seed、step、eval_seed、action_offset、attempt_count、weight_source、status、rc、fallback、success、goal、termination、contacts、attributed、terminal_frame、DS、route、comfort。另存匿名原始事件、调度记录与实际查询种子。只导出原始行。历史 40 和旧 B41 如在原 reports/{u_main,u_team,u_either,u_either2}/rows.json 有逐回合 contacts，直接转存这四个 run 已有的匿名 case、run、contacts 原字段到 historical/contacts.csv，独立于新批。沿用原报告路径（通常 P/rcsd/rc240_1222/reports），不可读则留空记录，不推断、不重评、不遍历校验。
4. 最终只回报 GitHub 提交链接、完成的训练和回合数、复用项、技术阻塞、断点与恢复命令。服务器不做分析，不核验哈希或校验文件，不按分数触发后续任务。
