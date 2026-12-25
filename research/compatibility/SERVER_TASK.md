# 服务器 Codex 执行单　P1 / P2 / P3

**只负责实现代码、运行实验、校验产物、提交并推送。** 请读完 [本轮实验方案](README.md)，按其中的冻结规则、实际配方和上限执行。仅做程序所需的数值计算、自动选组与工程校验。不要分析结果，不要计算效果汇总、显著性或得失，不要出图、写结论或推荐下一步。授权资源可用时跟踪到任务结束并导出原始记录，不能只搭建脚手架或提交后台任务。

## 0　同步与清单

只用 `IDayday/alpamayo-2-Edge---RL`。先检查远端、状态和可用空间，fetch 后在包含本单的版本运行。若工作区不干净或有分叉，用新的独立 worktree，不重置、清理或覆盖用户文件。记录所用 Git SHA。按本机已有授权、设备调度和停止约定执行，保留主机、容器、文件锁和 STOP/PAUSE/FAILED 检查。不要硬编码设备、复用旧脚本的机器标识或修改历史档案。

以下命令从仓库根运行。O 为本轮新建的私有工作目录，优先使用服务器已有实验盘，路径绝不能指向旧实验。禁用 Python 优化模式。清单工具只写新目录，**不会启动训练**。

```bash
set -eu
: "${O:?set O to a fresh private run directory}"
unset PYTHONOPTIMIZE
python3 -m unittest discover -s research/compatibility -v
python3 -m research.compatibility.plan prepare "$O/plan"
mkdir -p "$O/P1" "$O/P2" "$O/P3" "$O/audit"
```

续跑使用已登记的同一个 O。若清单存在，按 `lock.json` 校验源表、工具与工件摘要后跳过，不删旧结果。每项任务以配置、权重、数据、分区和代码哈希作为复用键，原子写出，只有完整且哈希一致的任务才跳过。记录缺失和错误并继续能独立完成的部分。

## 1　接入已有资产

- 先从已有调用记录、环境配置和授权目录定位 A 轮档案 Y、Stage 1 私有目录 H、Stage 1.5 私有目录 H15、推理入口 P、NavSafe 及模型和特征缓存。参照 [Stage 1 复现说明](../h2h3/stage1/scripts/README.md)、[Stage 1.5 接口](../h2h3/stage15/results/REPRODUCE.md) 和 [preflight.py](../h2h3/stage15/results/scripts/preflight.py)。只读核验 `Y/study/main/{built.json,library.json,tune.json,proxy.pt,Q192.pt}`、`Y/training/local/design.json`、root 头和原始训练器身份，查 `H/inputs`、`H/audit`、`H15/B/heads.json`、`H15/prefix`。公开 [checkpoints.csv](../h2h3/stage15/results/B/checkpoints.csv) 是索引。G00 的 100、500 步是历史重放快照，只用于附加测量。不要重跑 Stage 1/1.5。
- 按 [common15.py](../h2h3/stage15/results/scripts/common15.py) 以 `sorted(Y/reports/root/rows.json 的键)` 从 1 起映射 cNNN，按 `library["groups"][token][idx]` 取 0 基分支，核对每条 teacher_sha、程序及时间。用 [audit_h.py](../h2h3/stage1/scripts/audit_h.py) 的方式对新分区实际引用到的 name 核验 `Y/features` 头、大小、RGB 和文件摘要。优先读已核验的 EMBED_CACHE，再从 Y 暂存所缺分片。旧 staged_verified 仅覆盖旧分配。不能依赖文件名相同、跨轮 candidate 编号或缓存数量相同。严禁全库重渲染和重新采集。
- 在新目录编写适配器，从已有授权 `learn.py`、`tail.py`、`tracker.py` 及服务器推理代码复用逻辑。对照 [supervision.py](../reference/supervision.py)、[prefix.py](../h2h3/stage15/results/scripts/prefix.py)、[fm15.py](../h2h3/stage15/results/scripts/fm15.py)。旧 `fit_h.py`、`prefix.py`、`replays.py` 写死了旧臂、旧目录或检查点，不可直接作为启动器。根目录 `train.sh` 和旧父模型配方不适用于本次训练。
- 先锁环境、分支映射、方法和采样日程。实际梯度和私有训练/仿真适配需要服务器实现。公共代理、假数据和测试夹具不得充当实验产物。

## 2　运行顺序

1. **P1** 按 [第 3 节](README.md) 读取缓存、运行核心测量、填 `$O/P1/root.csv`。保留所有 652 个键及缺失状态。不要把标签或闭环结果传给选组程序。用下列固定命令封存组别和后续任务。校验两份锁后运行入选组补充测量。
2. **P2** 按 `locked/p2.csv` 实现共同预热、深拷贝状态、单次分叉与未聚合探针保存，先锁注入计划和更新前测量。最多 1,100 步。只检查运行有效性，不依据 P2 效果筛选、暂停或扩展 P3。
3. **P3** 从 root 按 `locked/train.csv`、`slots.csv` 训练 30 个 100 步头。核验每组同种子的五臂曝光和分母完全配对。按 `eval.csv` 执行独立原生回合，先检查 root 重置。改用显式 head 映射和更新步数，参考 [resident15.py](../h2h3/stage15/results/scripts/resident15.py)、[compile_a.py](../h2h3/stage15/results/scripts/compile_a.py)。切头发生在第 0 帧，严格核实全部张量和运行 ID，调用原生 `validate_episode`，出现回退或错误时原样标记。保存原始输出及初始输入一致性标记。不得按成败重跑。

```bash
python3 -m research.compatibility.plan freeze "$O/plan" "$O/P1/root.csv" "$O/locked"
```

预算表以 [README](README.md) 为准。独立处理可恢复错误。GPU 总预算到达 8 GPU·小时，或本阶段步数/回合用尽，即停止相应新开销，保留已跑部分。若缺少必要输入、无授权或无法完成锁定，保留明确的机器状态和缺失项，继续其他可执行任务。不得改变预先规则凑足数量。

## 3　交付

将新增可复现的脱敏代码、测试、命令、原始数值、锁和工程状态存放在 `research/compatibility/results/`，按 [产物契约](README.md) 组织。服务器私有运行目录与已发布历史保持只读边界。写 `SHA256SUMS`，在干净临时目录验证键、数量、分片和哈希。大文件与敏感信息只在服务器保留。只暂存本次新增代码和实验产物，检查暂存差异与敏感信息，运行测试，再正常 commit 和 push 到该仓库。主分支保护或远端出现冲突时推独立结果分支，不强推。

最终只回复 commit、分支、结果目录链接、各阶段任务完成数/未完成数、实际资源消耗及技术阻塞。不要附带实验解读。
