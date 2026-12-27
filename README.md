# Alpamayo 2 Edge · NavSafe 闭环后训练

| 版本 | NavSafe DS | 官方成功 | 算法与默认训练配置 |
| --- | ---: | ---: | --- |
| 原始 Alpamayo 2 Edge | 65.89 | 142/280 | [原生评测](evaluate.py) |
| R-CSD v40 | 80.80 | 203/280 | [R-CSD](#rcsd) · [配置](configs/default.json) |
| **RC102 · 10,000 步** | **85.01** | **221/280** | [多专家示范与原动作头训练](rc102/README.md) · [配置](configs/rc102.json) |
| u_either · 跨场景选轨 | **90.94** | **242/280** | [NavSafe 逐场记录](research/cross_domain/NavSafe_matched_280.csv) · [版本对比](research/cross_domain/NavSafe_three_versions.html) |

训练与评测均使用 NavSafe 全量 280 场。表中是历史闭环实验成绩，衡量同集学习效果。各训练版本评测时均由 Edge 从头独立驾驶。

## HUGSIM 与 WorldEngine · 2026-12-24

[结果与设置](research/cross_domain/README.md) · [33 组短训和两域长训配置](research/cross_domain/settings.json) · [离线 HTML 总览](research/cross_domain/CrossDomain90.html)

两域分别从原始 Edge 训练，采用 NavSafe 90.94 版的示范选择方案。快照分开报告训练中的自主驾驶表现与历史独立测试成绩。本轮独立测试尚未完成。

## 当前研究 · 成功示范对学生的学习价值

[六阶段实验安排](research/student_value/README.md) · [执行与接续](research/student_value/RUNBOOK.md) · [阶段判据](research/student_value/PROTOCOL.md) · [A 与 C41 全量证据](research/student_value/EVIDENCE.md)

## 研究进展 · 联合选择介入时刻和专家程序

[研究首页](research/README.md) · [路线回顾](research/HISTORY.md) · [算法](research/ALGORITHM.md) · [理论推导](research/theory/CORE.md) · [学生可学习性](research/LEARNABILITY.md) · [实验结果](research/RESULTS.md) · [复核代码](research/REPRODUCE.md)

在 85 分版基础上，给每个失败场景保留多条成功闭环修正，联合选择同一学生能学的整条示范。第一轮三组配对训练的 NavSafe 平均 DS 为 **88.11**，逐场独立选择为 **86.49**。第二轮加入成功保留和梯度保护后，最佳单次 **89.89（238/280）**，相同权重重跑 **89.49**。均由原生 Edge 独立驾驶，训练与评测使用同一批场景。域外泛化另行报告。

## RC102 · 85.01 分版

在训练阶段从失败前的学生状态分叉，让 PDM-Closed、两版 DriveRL 和避障策略接力生成示范。通过相机回放验证后，把专家实际执行的轨迹反解为 Edge 动作，混合原有成功行为，继续训练完整动作头。测试只加载原生动作头。见[完整训练顺序、默认配置与复现范围](rc102/README.md)。原有 `train.sh` 和 `configs/default.json` 保留 R-CSD 默认行为。

<a id="rcsd"></a>

## R-CSD · 80.80 分版

基于 [Alpamayo 2 Edge](https://github.com/NVlabs/alpamayo2-edge) 和 [NavSafe](https://github.com/VAIL-UCLA/NavSafe-infty) 的闭环后训练实现。采用 [Reward Corrected Self-Distillation（R-CSD）](https://arxiv.org/abs/2612.29249)，冻结视觉语言模型，训练完整动作头（198,769,666 个参数）。

## 实测结果

| 模型 | 优化器更新次数 | NavSafe Driving Score | 成功场景 |
| --- | ---: | ---: | ---: |
| 原始 Edge | 0 | 65.89 | 142/280 |
| 第 40 批，平均分最高 | 6,190 | **80.80** | 203/280 |
| 第 60 批，训练结束 | 9,070 | 80.30 | **204/280** |

训练和评测使用相同的 280 个 NavSafe 场景，未留出验证集。表中为原实验记录，衡量同集学习效果，不能据此判断跨场景泛化。评测固定种子为 0，每次只生成一条计划，全程由学生模型驾驶。

## 算法流程

1. **闭环采集**。在学生实际到达的状态下，共享一份视觉语言上下文，从 8 份放大至 1.3 倍的高斯噪声出发，进行 10 步 Euler 采样。每条计划长 6.4 秒，随机执行其中一条，0.5 秒后重新规划。
2. **检查与修正**。用交通参与者、可行驶区域、日志路线走廊和相对进度检查候选。对不合格或余量不足的计划，优化加速度与曲率的 Bernstein 系数，最多 120 步，最后用道路多边形等条件复核。几何信息仅用于生成训练目标。未执行的候选共享交通未来估计，局部通过不保证整段驾驶成功。
3. **构造监督**。优先使用通过检查的修正轨迹。仍不合格的候选从同一决策的正例中选目标，保留原始噪声。未经修正的合格计划用新噪声自蒸馏。全部合格、无正例或有效参考未来不足 4 秒的决策跳过监督。
4. **更新策略**。分别计算原不合格组和合格组的流匹配均方误差，权重为 1 和 0.25。每批采完 16 个场景后打乱有效决策，训练 10 遍，同步发布动作头，再用新策略采集。

## 默认训练配置

[configs/default.json](configs/default.json) 由训练入口自动读取。单机 8 卡，每卡 2 路仿真。共 3 轮，每轮遍历 280 个场景并按历史难度加采 40 次，共 960 次访问、60 批。每次优化器更新最多使用 16 组决策。AdamW 学习率前 3 批预热至 1e-5，再余弦降至 1e-6。实际更新次数随有效决策数变化。

## 使用

需要 Linux、Python 3.12、支持 BF16 的 NVIDIA GPU、充足的共享内存和磁盘。模型权重、场景资产及 NuRec 运行时需按上游说明另行准备。原实验使用 PyTorch 2.10.0+cu128。模型与仿真使用独立环境。

1. 按 [NavSafe 安装说明](https://github.com/VAIL-UCLA/NavSafe-infty/tree/64f2a772c9b73bb3be3c7220b5bfadb3f8f3af9b) 配好仿真环境和数据。在该环境中，从本仓库根目录运行 `python -m pip install ./plugin` 注册训练和评测策略。
2. 在模型环境中安装依赖，使用与实验一致的 Edge 源码。将下列路径改为本机绝对路径。

```bash
python -m pip install -r requirements.txt
git clone https://github.com/NVlabs/alpamayo2-edge.git ../alpamayo2-edge
git -C ../alpamayo2-edge checkout 02f55a7aeabc1a2b9f7a80445c08e40bddc89f5e

export NAVSAFE_ROOT=/path/to/NavSafe-infty
export NAVSAFE_PYTHON=/path/to/navsafe-venv/bin/python
export NAVSAFE_DATA_ROOT=/path/to/navsafe-snapshot
export WE_MODEL=/path/to/Alpamayo2-Edge
export NRE_BIN=/path/to/nurec/run
export PYTHONPATH="$(realpath ../alpamayo2-edge/src):$NAVSAFE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
```

`WE_MODEL` 指向[原始权重](https://huggingface.co/nvidia/Alpamayo2-Edge)。数据目录下应有 `full_test/*/manifest.json` 和对应的 USDZ。默认 [renderer.sh](renderer.sh) 使用支持 `serve-grpc` 的 NuRec 可执行文件。如使用容器，可将 `RCSD_RENDERER` 设为自己的 Bash 启动脚本绝对路径，参数依次为 `serve GPU编号 端口`，每路服务需在前台运行并能访问全部场景。

3. 在模型环境运行测试、训练与评测。评测使用单卡串行运行，输出目录应为新目录。

```bash
python -m unittest discover -s tests -v
bash train.sh runs/rcsd

python evaluate.py runs/baseline
python evaluate.py runs/eval40 --head runs/rcsd/edge_0040.pt
python evaluate.py runs/eval60 --head runs/rcsd/edge_0060.pt
```

训练按批保存动作头、摘要和恢复状态。用同一配置和目录重新运行训练命令可从最近完成的批次恢复。自定义配置可复制默认文件并设置 `RCSD_CONFIG` 为副本的绝对路径。评测时保留动作头旁同名的 JSON 摘要，汇总分数写入评测目录的 `results.json`。
