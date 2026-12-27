# 服务器适配与复用说明

本轮由服务器 Codex 完成实现、运行、研究分析和按协议判定。历史目录只读。旧任务单的“只导出原始记录”限于当时任务。P29–P30 仍暂停，A 和 C41 已完成。不要调用旧队列、根目录训练脚本、历史审计或通知入口。不核验哈希，不做文件校验。下文是适配说明，实际派发依本轮阶段计划。

## 1　把历史数据、训练输入和评测道路分开

| 来源 | 可以直接复用 | 使用边界 |
| --- | --- | --- |
| [A 轮](../full_selection/results/) | `plan/assignments.csv`、`menus.csv`（同属 plan）、`predictions.csv`、`fixed/`、`native/episodes.csv`、`status.csv`；[父参照](../results/navsafe.csv) 用 root，[驾驶记录编号](../h2h3/stage1/design/cases.csv) 用 drive | 同集开发。固定前向只覆盖七套方案的入选分支并集和保留帧，不能当作整个候选库的教师标签或梯度 |
| [C41](../selection_scope/results/) | `native/episodes.csv`、`historical/contacts.csv` 与 [旧记录](../cross_domain/NavSafe_all_runs.csv) 的原有配对 | 只用于回顾。父头为 j_protected。旧 export.py 有一处新头来源文案写为 RC102，重建元数据应使用实际训练配方与初始化记录。不要把 C 的 control_training.step 或命令梯度上限带入 A |
| [原服务器训练入口](../full_selection/results/scripts/) | A 轮私有环境中的 learn、tracker、edge_server、RC102 及早期 A 轮头，分层图像与特征缓存 | GitHub 无完整权重、原始观测、私有训练库和仿真资产。公开逐回合分数无法逆推出动作梯度 |
| [跨域记录](../cross_domain/README.md) | 对应环境的原生仿真适配与历史设置 | 历史 HUGSIM、WorldEngine 用过不同初始头和训练配方。历史分数仅作背景，不能拼入新策略的对照；本轮不在这两域训练 |

**数据隔离由实际用途决定。** 旧 280 场、43 条 drive 均已用于研究。切折、换种子、换训练顺序或把历史学生头重新跑一遍，都不能构成新道路。先按本轮协议给来源 drive 及其派生日志、切片、合成变体分配同一角色，冻结匿名映射。校准数据只供估值，测试数据不进教师搜索、缓存拟合、保留训练、阈值设定或选模。没有可用独立记录时，保留已完成的开发结果，对缺少独立证据的任务报告阻塞。不同域各报原指标，禁止跨域直接平均分数。

## 2　从原有代码建立隔离适配器

以下路径相对仓库根。所有新脚本、计划、分析与脱敏导出都放在本轮目录。服务器沿用原私有模型与仿真环境，保留 `WE_MODEL`、`NAVSAFE_ROOT`、`NAVSAFE_PYTHON`、`NAVSAFE_DATA_ROOT`、`NRE_BIN`、`P`、`Y` 和原设备授权。Y 指原 A 工作区。新适配器使用独立持久化工作区 O，按批隔离中间产物，重启回到同一工作区。历史环境不可把输出指回旧目录。

1. **父头。** 参考 [A 的 jobs.py](../full_selection/results/scripts/jobs.py) 中 checkpoint。RC102 读取 `P/rcsd/rc102_long_1221/train/u10000/policy.json` 的 snapshot。交叉学生 joint 优先取 `Y/training/joint/result.json` 的 snapshot，不能默认映射到 joint2、joint3 或 C。旧代码把 joint 用作调度占位符，新映射必须显式登记真实父头。每个学生从本人的冻结参数开始，独立初始化优化器。
2. **候选库。** A 私有 `Y/study/main/library.json`、`tune.json`、`Q192.pt`、`proxy.pt` 和 `Y/training/nearest/design.json` 保持原意。A 匿名 case 按 `Y/reports/root/rows.json` 完整键序映射。用 [forward.py](../full_selection/forward.py) 的 assignment 读取场内编号，用 `book['groups'][token][candidate]` 取得 owner。新库单独编号。新记录需要构造示范时，只在已获准的训练集上按 [A 搜索配方](../recipe.json) 和 [资格定义](../ALGORITHM.md) 复用原多分支生成器。可参考 [rc102](../../rc102/README.md) 的 `rc102.teacher.mine`、`rc102.teacher.render`、`rc102.encode` 适配环境接口。原 RC102 入口的筛选规则和单一入选结果不能替代 A 的多分支库。保留完整前缀、分支决策、专家动作、角色、有效掩码与场景内采样权重。缺少合格解的场景继续纳入评测。
3. **缓存。** 参照 [cache.py](../full_selection/results/scripts/cache.py) 的 feature、bank 和 splitloss_parts，复用同一观测历史、同一冻结编码器及预处理的视觉输入与 KV。原查找顺序为 O/features、EMBED_CACHE、LOCAL、FEATURES。按库、观测历史、父头、动作噪声、去噪相位和监督角色分开可变缓存。交叉时固定候选内容，交换的是选中的分支，不交换父头专属表示。重新计算每个父头的原生计划、去噪轨迹、依赖动作头的中间状态、保留目标、局部响应与梯度。相同输入只计算一次。旧的 192 维近似、控制误差 C 与真正 FM 标签分列；缺少原始标签时不能改名替代。
4. **训练。** 从 [prepare.py](../full_selection/results/scripts/prepare.py)、[train.py](../full_selection/results/scripts/train.py) 提取 `learn.order`、`learn.Master`、`learn.step_loss`、`learn.rate` 与恢复机制。传入新角色表、分配及真实父头，去掉原来固定七套分配、root 以及 280 场的硬编码。A 默认每次 3,000 步、两路数据并行、全局 8 槽（5 修复池含前缀、3 保留），更新动作头末五层、末端归一化与输出投影，tracking、preserve=1、cap=0，轮转取十个去噪时点中的四个。FP32 master、fused AdamW、零权重衰减、全局裁剪 1、峰值 8e−6、预热 80、末 900 步余弦降至 20%。全候选混合须把每次抽中的场景再映射到完整分支，再从该分支取帧，不能沿用每场恒定 owner 的旧分区。锁定场景抽样流，分支、时间、噪声、评测各用独立随机流。记录实际曝光。
5. **自主评测。** 参考 [C41 运行代码](../selection_scope/results/scripts/) 的 native.py、episode.sh、edge_adapter.py、predict456.py 和 export.py。复用常驻模型、渲染服务与进程池，替换场景映射、命名空间、固定头数、旧实验特例与导出标签。NavSafe 使用同批同场分块，同训练顺序下的对照在同一 lane 轮换位置并分别重置交通、历史、控制器与动作随机状态。10 Hz，0 和 5 帧预热，8 帧首控，每 5 帧重规划，原生十步采样，每次一条。主评测默认 seed 0、额外偏移 0。仅校准任务按协议使用其他随机流。禁止重放旧推理结果、专家接管、换头和评分选轨。其他域使用各自原生接口。

## 3　并行、恢复和记录

- **按语义去重。** 训练键包括父头、数据版本与角色、完整分配或动态采样序列、保留池、损失、顺序、步数和优化时钟。新方法和旧方法只有名称不同、其余训练输入完全相同时，共用一次训练并登记别名。相同发布权重的重评按批次、环境、场景、重置、噪声、推理设置另记任务。重复使用同一结果不增加独立样本。预定复评不能拿旧分数替代。
- **并行与锁。** 参照 C41 的 control.py、dispatch.py、worker.sh、gpu_meter.py 和 jobs.py。把历史主机表、缓存驻留位置、端口范围改成当前服务器授权配置。所有并发批次共用资源与端口预约，模型和模拟器按作业租约释放。先投递缓存已就绪的独立任务，按实际空余资源补位。不同任务可并发，单个优化器内部保持原同步语义。只使用本机或集群内部事件通知，不向外部发送消息。
- **中断续跑。** 训练每 500 步及终点保存各 rank 的 FP32 主参数、发布参数、AdamW、随机状态、模式、采样游标，原子发布共同已提交步。恢复只读最近完整提交点。任务先获得互斥锁，基于实际进程、有效租约与退出事件处理陈旧 owner；不得只因存在旧 PID 记录而永久等待。停机信号立即停止投递，安全保存进度。仅技术错误续跑缺失任务，保留各次尝试。正常失败、碰撞、驶离及低分均属正式结果，不重跑。不可恢复的任务记 blocked，继续其他可执行项。
- **发布。** 脱敏保存实际配置、匿名分配、任务引用及别名、预测时间、真实槽位、损失与断点索引。逐回合至少保存阶段、来源域、批次、匿名 drive/case、父头、学生头、分配臂、训练与评测种子、步数、执行位置、实际权重来源、尝试次数、状态、回退、DS、路线、成功、到达、终止原因、接触与责任字段。私有 O 保留重建估值需要的原始历史和动作，不上传模型、图像、私有路径、设备身份、密钥或原始场景编号。将分析程序、配对结果、判定依据、剩余预算和下一可执行项随阶段提交。只暂存本轮文件，正常推送，不覆盖他人修改。
