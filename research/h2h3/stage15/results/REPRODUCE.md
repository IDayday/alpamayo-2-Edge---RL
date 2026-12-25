# 公开复算和服务器接口

## 只读 CPU 复算

从当前仓库根目录运行。需要 Python 3.11+ 和 NumPy，指定一个尚不存在的输出目录。复算不需要模型、私有数据集或 GPU。

```bash
set -eu
p=research/h2h3/stage15/results
python3 -m unittest discover -s research/h2h3 -v
PYTHONPATH=. python3 "$p/scripts/replicate.py" "runs/verify15-$(date -u +%Y%m%dT%H%M%SZ)"
```

程序先校验 SHA256SUMS，再从已登记的输入重算 A 的 112 项评分、B 的方向和偏移、C 配对统计及主要余量归并、D 的 drive 切分与候选对过滤。图可在结果副本上运行 `python3 scripts/figures.py .` 重绘。A 的输入分层用 `python3 scripts/strata.py A OUTPUT_DIR`，输出目录须存在。完整重算不会发起服务器训练。

- **A** 原始指标与控制、事件、输入摘要分开存储。keyframes.csv.gz 每行一个推理时刻。execution.csv 为启动顺序，expected_index 为计划索引。表中 sha 是服务器原记录的摘要。公共文件无法单独证明摄像机数据、权重和执行进程的来源。
- **B** 每份小型 NPZ 只含匿名控制量与配对标识。四个面板目录由各自的 SEALED.json 约束。步骤与权重身份映射见 checkpoints.csv。scores 目录含逐场误差和三项偏移。3000_out、3000_blocks 只在 audit32 K4 作为事后消融。192 和 384 表示基底秩，其他数字表示步数。K 值和面板由路径明确给出。
- **C** window_scores.csv.gz 为逐窗口统计，event_trace.csv.gz 为重点案例的逐 tick 几何与父轨迹对齐，input_trace.csv.gz 记录输入与回放误差摘要。公开的 SEALED.json 引用解压后的表。margins.csv 先封存，再由 report_c.py 合并第一阶段标签。paired.csv 中 observed 为 B 减 A，summary.csv 中 AP_A 和 AP_B 分别为该行两头的退化 AP。exclude4 为 1 时剔除四个历史案例。空值不代表零。事件终止原因与官方 success 是两个不同字段，标签以官方且严格的联合判定为准。
- **D** grid.csv 中未计分的条目保留空值。teachers.csv 的 idx 是场内编号，对应 pairs.csv 的 i、j。catalog.csv 中 keep_train 是原始保留样本池成员资格，drive_seen 指在既有 280 场出现。分区是对未来流程的演示，不能把现有材料变为独立确认数据。

## 服务器复现接口

下列脚本用于理解与移植原始执行，依赖经授权的同版本研究档案。仓库不含训练权重、临时缓存、相机、车道和实体原始记录。环境变量 O 为独立运行目录，R 为新工作树，S 为 Stage 1 公开目录，H 为其私有运行档案，Y 为 A 轮实验根，P 为其训练环境，CODE 为本次脚本根，OFF 为 NavSafe 根，WE_MODEL、EMBED_CACHE、EVAL_VENV 分别定位模型、缓存和仿真 Python 环境。将研究代码和依赖加入 Python 路径。AUTHORIZED_HOST、AUTHORIZED_UID 与设备可见列表由本地授权系统在执行时提供。保留停止标记检查。不要复用已有运行目录启动写操作。

1. 按[任务计划](../README.md)重建 CPU 复核、plan、cached 和版本文件。preflight.py 对照库、历史配方、权重及分片，lock15.py 记录新锁。格式化后的脚本散列与原运行脚本不同。复现实验须建立自己的锁，不得伪造原始散列。
2. A 使用 replays.py、resident15.py 和 edge_adapter.py 独立采集，compile_a.py 从实际记录复核身份，使用 stage15.replay 评分。外部启动脚本负责指定渲染服务和通道。仅在完整复现实验时使用。
3. B 的 prefix.py 只对指定研究训练器的源码执行带匹配计数断言的前缀截取。prepare_b.py 校验原始轨迹。basis384.py 运行 CPU 线性解。fm15.py 使用前缀输入和原生十步采样，anchor.py 为同实现的四锚点任务子集。pack_b.py 和 report_b.py 分别封存和计分。失败的合批试验不进入复算。
4. C 的 history15.py、recover.py 和 lanes.py 调用 replay_backend 中的无渲染环境。restore.py 和 fullrows.py 恢复可用输入，fullfm.py 补算缺失的非锚点。roll15.py 建立局部线性化与固定交通分支，fork15.py 按相同起点推进半反应交通，events15.py 处理历史和新复评的原生执行记录。pack_c.py、report_c.py 分别计算封存表和统计表。交通管理器持有模块对象时按模块身份复用，仅深拷贝动态状态。失败的尝试保留独立记录。
5. D 的 bank15.py 只读取父策略、教师和分组。check_ext.py 重新验证历史封存件。meter.py 和 cost15.py 记录采样与设备时间。公开表有逐场控制统计，无法直接从这些统计重新渲染场景或独立恢复策略梯度。

## C4 更正核对

原始运行在 C 下保留初版的分支、封存表和计分，新版以 C/isolated 为单独输出根。公共代码只发布逐分支隔离后的实现。完成 fork15.py 的三组起点后，isolate.py 以并发数、轮数为两个参数，读取原分组完成记录排序并复用 C/roll 的计划，重建 C/isolated 内三组半反应分支。pack_c.py 从该目录读取分支，report_c.py 对其 sealed 子目录评分，再用 verify_isolation.py 对照两次逐起点的数组和封存摘要。公开的原版统计只用于核对差异。若从发布版重新生成两次分支，两次都含隔离修正，不能重现旧缺陷。复算不依赖重新运行旧代码。
