# RC102 · 多专家示范与原生动作头训练

NavSafe 同集 280 场，RC102 第 10,000 步的历史闭环均分为 **85.01 DS，221 场官方成功**。评测从场景起点运行，每个决策只生成一条 Edge 计划，全程没有专家接管。所有训练、筛选和选模均用过这批场景。成绩反映同集学习效果，不能据此推断跨场景泛化。

## 学生究竟学什么

1. 冻结采集策略，保存相机闭环行驶记录。对失败轨迹通常回溯约 3 秒，在同一模拟器状态上先试 PDM-Closed。可优先重试曾经有用的专家顺序。按碰撞、僵持、到达质量选择 DriveRL、侧向候选或减速让行，再交给下一位专家。每个起点最多四个叶子，必要时回到第 8 帧。相同学生前缀和部分 DriveRL 前缀通过 Linux 进程分叉共享。
2. 正式专家库要求到达目标、零接触、DS 至少 80、舒适度至少 0.8、没有路线回退且剩余至少 4 秒。用相机重新运行同一分支，要求两次实际执行记录一致。地图和交通真值只用于训练期的规划、验证与损失计算。NavSafe 的特殊保持任务单独跳过专家搜索，仍保留在全量评测中。
3. 在实际到达的状态，按 0.5 秒间隔提取相机、历史和导航。用 Edge 自带运动模型把专家实际走过的未来 40 至 64 个位置反解为加速度和曲率。反解最大位置误差超过 0.5 米时尝试 40 点，仍不合格则剔除。介入首帧不合格会拒绝该场景。成功回放帧保留冻结采集模型在相同观测下的原始计划。
4. 冻结视觉语言模型，训练原动作头全部 198,769,666 个参数。缓存采集模型的 10 步 Euler 去噪状态和速度场。在相同状态上计算学生与采集模型的速度场之差，拟合目标动作相对原始计划的变化量。把速度场差沿缓存路径积分，得到局部的终点估计。此处使用一阶近似。真实推理仍完整执行学生的 10 步采样。
5. 训练目标为 `L_field + 0.25 L_xy + 0.35 L_clearance`。速度场误差在第 1–5、6–20、21–64 点的相对权重为 5、2、1。位置项综合前 1 秒、前 3 秒和有效全段的误差。前 4 秒安全间距目标受示范实际间距限制，车辆、道路边界的上限分别为 0.35 米、0.20 米。每步 5 个专家场景加 3 个行为保留场景，风险和历史退化回放提高采样优先级与损失权重。

部署只使用 [原生推理入口](../evaluate.py) 和原模型的 `expert` 权重字典。这个字段是 Edge 的动作头。多专家规划器、训练场景表、地图真值、训练损失均不参与评测。此版本没有单独的轨迹修正模块。

## 权重顺序与原实验配置

| 阶段 | 优化器更新 | 数据与作用 | 权重 SHA-256 前 12 位 |
| --- | ---: | --- | --- |
| R-CSD v60 | 累计 9,070 | 旧版训练末期，作为后续起点 | `8e7f6460c7cf` |
| 自适应探索 | +128 | 24 场，按失败数量将候选预算从 8 增至最多 64，使用原 R-CSD 目标 | `ffd6e823cc18` |
| Fast360 | +360 | PDM 示范与成功保留，单卡每步 3+1 | `4cd82d0fe1d1` |
| RC101 预热 | +24 | 55 场，每步 4+4 | `65faa1f3c3d0` |
| RC101 主训练 | +480 | 102 场起步，第 241 步增至 133 场，专家顺序保持 | `6e4a599d9711` |
| RC102 长训 | +10,000 | 34 场专家监督，99 场行为保留 | `18e54e4b60ca` |

R-CSD v40 是 80.80 分的历史对照。后续训练实际从 v60 延续。各阶段重新初始化 AdamW。RC101 与 RC102 的去噪路径和成功行为参照均来自冻结的 Fast360，RC102 的参数初始值来自 RC101 的 480 步权重。

[默认配置](../configs/rc102.json) 使用全局批量 8、FP32 主参数、BF16 前向、梯度裁剪 1.0、零权重衰减。长训前 100 步线性预热至 3e-6，第 7,000 步后余弦衰减至 6e-7。每 500 步保存，正式评测 2k、4k、6k、10k。训练总计访问 80,000 次，共有 873 个专家窗口和 325 个保留窗口。每个专家场景的介入首帧访问 191 次。

[历史训练日程](../configs/rc102_curriculum.json) 记录排序后的场景序号、训练角色、决策帧、相对介入时刻的候选专家顺序，以及阶段纳入顺序。序号从 0 开始，仅供重建当时的训练批次。此配置依赖原 280 场，使用了该集合上的历史结果，不能用作独立测试协议。没有保存图像、位置、实际动作、逐场得分或推理查找表。新数据可省略 `--selection` 和 `--roster`，从当前学生闭环重新采集。

## 准备环境

沿用[根目录的安装说明](../README.md#使用)，在仓库根目录操作。模型环境运行编码、训练、评测和各命令入口。NavSafe 环境运行状态专家与相机模拟器，需能导入 nuPlan、PyTorch 和 DriveRL 的依赖。安装仓库原有的 `plugin` 后，再安装训练专用插件。CPU 分叉需要 Linux。使用本地检出的 [DriveZero 固定版本](https://github.com/XiaomiAutoL3/DriveZero/tree/73f4cd3bdc2afe3ea042b3dd276b025cdc5d83f4) 和其发布的 2400、3800 权重。以下准备脚本复制所需文件到新目录，在副本中接入 NavSafe 向量地图。仓库不分发上游源码、权重或仿真资产。

```bash
"$NAVSAFE_PYTHON" -m pip install ./plugin ./rc102/teacher/plugin
git clone https://github.com/XiaomiAutoL3/DriveZero.git ../DriveZero
git -C ../DriveZero checkout 73f4cd3bdc2afe3ea042b3dd276b025cdc5d83f4
export DRIVERL_HOME="$PWD/runs/driverl-runtime"
python -m rc102.teacher.prepare_driverl ../DriveZero "$DRIVERL_HOME"
# 如果 nuPlan 来自本机源码，设置该源码目录。已安装到仿真环境时可省略。
export RC102_SIM_PATH=/path/to/nuplan-devkit
python -m unittest discover -s tests -v
```

## 沿历史训练顺序运行

以下是手工执行的阶段命令。已具备 Fast360 和相应训练集时可直接从 RC101 开始。仅续训 RC102 时，需要 480 步头和由同一 Fast360 编码的完整训练集。原始资产与各阶段模型文件需本地准备，或先运行前面的训练。预留相机与 KV 缓存空间。

### 1　从 v60 到 Fast360

```bash
V60=runs/rcsd/edge_0060.pt
R=runs/rc102
mkdir -p "$R"
python evaluate.py "$R/v60_eval" --head "$V60"
python -m rc102.curriculum "$R/v60_eval" "$R/lists"
python -m rc102.bootstrap "$R/v60_eval" "$R/explore" --head "$V60"

A="$R/explore/head.pt"
python evaluate.py "$R/explore_eval" --head "$A"
python -m rc102.teacher.mine "$R/explore_eval" "$R/early_bank" --selection "$R/lists/fast360.json"
python -m rc102.teacher.render "$R/early_bank" "$R/early_replays"
python -m rc102.encode "$R/early_replays" "$R/early_data" --head "$A"
bash train_rc102.sh fast360 "$R/early_data" "$A" "$R/fast" --roster "$R/lists/fast360_frames.json"
```

早期 PDM 示范以成功、无接触且优于学生为准。后续多专家库增加舒适度条件。Fast360 每场预留一个有效决策作诊断。这里的预留决策与训练样本来自同一场景。

### 2　多专家搜索、相机复验与原生动作头训练

```bash
F="$R/fast/u00360/head.pt"
python evaluate.py "$R/fast_eval" --head "$F"
python -m rc102.teacher.mine "$R/fast_eval" "$R/bank" --selection "$R/lists/pool.json"
python -m rc102.teacher.render "$R/bank" "$R/replays"
python -m rc102.encode "$R/replays" "$R/data" --head "$F"

bash train_rc102.sh warm "$R/data" "$F" "$R/warm" --roster "$R/lists/warm_frames.json"
bash train_rc102.sh full "$R/data" "$R/warm/u00024/head.pt" "$R/full" \
  --roster "$R/lists/full_frames.json" --expanded "$R/lists/complete_frames.json"
bash train_rc102.sh long "$R/data" "$R/full/u00480/head.pt" "$R/long" \
  --roster "$R/lists/complete_frames.json"
```

`RC102_PLAN_ONLY=1` 只生成并核对训练清单。`RC102_WORLD` 可覆盖默认卡数，必须整除全局批量，少卡使用梯度累积。原实验 Fast360 为单卡，RC101 与 RC102 为单机 8 卡。使用相同目录、清单、初始头及卡数再次运行训练命令，可从最近保存的优化器状态恢复。重跑采集应使用新目录。

### 3　原生评测

```bash
for step in 02000 04000 06000 10000; do
  python evaluate.py "$R/eval_$step" --head "$R/long/u$step/head.pt"
done
```

| 末段更新 | NavSafe DS | 官方成功数 |
| --- | ---: | ---: |
| 2,000 | 83.45 | 220/280 |
| 4,000 | 84.16 | 219/280 |
| 6,000 | 84.80 | 217/280 |
| 10,000 | **85.01** | **221/280** |

输出 `head.pt` 与同目录 `head.json` 供评测做完整性校验。历史 85.01 分头的 SHA-256 为 `18e54e4b60ca24103d5b23f91a6c90b7fb4ea02604668b77896b5c665bdb097c`。本仓库只发布代码和配置。

## 复现范围

原实验使用跨节点采集和多次历史运行。此实现把搜索、渲染、编码和同步更新拆成单独的可移植命令，去掉集群依赖。公开日程按相同的场景目录重建原批次，示范本身仍须重跑仿真。相机渲染、数值精度和推理差异均可能改变成功状态。若场景角色、有效帧或回放与记录不符，历史配方会拒绝不匹配的数据。检查相应回放，再决定是否重新采集和生成新的训练清单。不要以替换失败结果或删除评测场景的方式补齐数字。

迁移检查覆盖原实验的采样日程、学习率、两例 CPU 专家回放、原生权重加载、动作解码和梯度链路。迁移后尚未从头执行完整 GPU 训练与全量评测。
