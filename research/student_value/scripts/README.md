# Student Value 执行入口

在仓库根目录设置指向本轮私有工作区的 O。该目录持有原始模型、作业租约、环境文件和检查点。接续时沿用同一目录。旧实验的输出目录保持只读。

```bash
export SV="$PWD/research/student_value"
source "$O/env"
bash "$SV/scripts/run.sh" status
python3 "$SV/flow.py" next
```

| 命令参数 | 行为 |
| --- | --- |
| all | 在既有许可和暂停状态下，按当前台账执行所有就绪工作 |
| resume | 在研究允许继续时解除本轮 PAUSE，从持久队列与已提交断点接续。STOP 保持生效 |
| status | 显示已记录节点、就绪节点、运行中作业和等待资源的作业 |
| pause | 暂停新派发。训练在下一次安全更新边界保存，正在仿真的回合正常落盘 |
| 具体节点，如 E2 | 仅当节点经 flow.py 释放时执行该节点，仍使用唯一协调租约 |

持续运行用 `bash "$SV/scripts/run.sh" all`，技术中断且原有许可仍有效时用 `bash "$SV/scripts/run.sh" resume`。已持有控制租约的进程继续负责派发。节点进展见[台账](../results/ledger.json)、[用量](../results/budget.csv)和[运行进度](../results/progress.md)。已结束的全流程没有后续就绪任务。

## 工作区约定

- R、SV、CODE、OUT 依次为仓库、研究目录、脚本目录和公开结果目录。私有 O 与这些目录隔离。
- P、Y、OLD2728 指向在线环境、原 A 资产和可复用条件缓存。训练从对应父头加载，保留样本、修复片段、前缀和 KV 沿用同一观测身份。WE_MODEL 为部署模型。EMBED_CACHE、LOCAL、FEATURES 为原有特征来源。
- NAV_ENV 与 RENDERER 提供原生环境和渲染服务。外域所需解释器、只读缓存及评分依赖由私有运行环境提供。外域入口按台账限制访问。
- 私有 hosts.json 保存已授权设备池。POLICY、CORE_POLICY、CORE_TEXT 指向当前调度约束。机器绑定、账号和目录值不写入仓库。
- 分区保存在私有 training 目录，每个真实训练头两个 rank。保留最近提交的完整 FP32、优化器、模型和随机状态。恢复沿用原步数、槽序和相位。在显存容纳不下完整 KV 时，将同一缓存放在主存，按原批取行。
- 每个配对块只在一个 worker 和 lane 上串行轮换。不同块并发。任务完成事件触发补位，常规资源巡检为 600 秒。共享卡的各进程时数相加会重复计时，设备时间按每张卡的占用时段并集另计。
- 各次尝试写入 logs 与 allocations。正式原生结果在 native 下按任务名保存。断点续跑跳过已有正式结果，包括碰撞和未到达。单个作业耗尽技术重试后保留错误记录，修复根因后仅提高该作业在私有 holds.json 内允许的总尝试次数。
- 只有协调者写台账。冻结节点的推送完成之前不派发对应训练。公开中间批次可含已完成训练和部分逐场记录。只在原生全量面板齐备后执行统计，外评封存至所有端点和测试任务完成。

具体配方与条件见[协议](../PROTOCOL.md)和[方法](../METHODS.md)。每个阶段的 frozen 目录给出对应的物理任务、别名、随机流与适用判据。

## 归档后的描述与资料

- `stability_detail.py` 从 S1 已有的分半方向和候选分数描述估值稳定性。它不读取新训练终点或改变台账，见[实现差异](../results/S1/ADAPTATION.md)。
- [TRACE300](../results/external/trace300/README.md) 是另外登记的开发资料。没有为它增加研究节点。`trace_panel.py` 在私有目录生成任务键，在仓库仅保存匿名来源分组与分配。它不打开场景文件。
- `trace_assets.py` 按 TRACE_ROOT、TRACE_FACTORY 和 WE_ASSETS 三个私有环境变量复用本地 WorldEngine 的压缩归档及随机访问索引。TRACE_UNPACKED_CSV 可提供已展开的场景目录。使用带 indexed_gzip 的原生索引解释器。参数 `--maps` 接入道路高度图与坐标变换，传入单个或多个私有任务键则按需展开对应背景。各场景共用文件锁，已有资产优先链接。该工具不调用策略、仿真器或评分程序。
