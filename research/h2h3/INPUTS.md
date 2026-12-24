# 服务器数据接口

[运行顺序](README.md) · [检验方法](PROTOCOL.md)

建议把模型、图像、响应矩阵、仿真状态、未匿名日志保留在服务器。下文约定与 [A 轮研究记录](../REPRODUCE.md) 对齐。所有数组文件使用 `numpy.savez`，字符串为 Unicode，不使用对象数组或 pickle。CSV 为带表头的 UTF-8 文件。

## 训练清单

`design/G01.json` 等文件的 `case_candidate` 是匿名 case 到该场局部候选编号的字典，与 [assignments.csv](../results/assignments.csv) 一致。按 `parent_sha256`、`library_sha256` 找到 A 轮父模型和同一版分支库。由服务器原有 case 映射恢复场景，抽查选择的入口、程序和教师 DS。不能按载入后的全局行号或删重后的顺序猜索引。读取 `training`、`round`、`evaluation` 并核对实际生效配置、保留权重和去噪缓存。文件只描述实验，内部调度和训练器需在服务器接入。

`assignment_digest` 是对该字典按键排序、无额外空格的 JSON 做 SHA-256。用 `research.h2h3.design.digest(actual_case_candidate)` 对训练器**实际读取**的方案复算并核对，逐任务保存权重 SHA-256。旧权重与配置无法确认时使用全新四格表。每个任务记录运行版本、硬件、执行顺序、随机流、步数、梯度与回退计数。

## 训练前响应和边界 CACHE

`forecast.py` 从服务器导出的单个 NPZ 读取下表。训练前需要父模型的响应与场景几何，仓库里的成败表不足以生成这些数组。四种组合共享同一 A 轮坐标系。测试中的二维矩阵只检验运算。

| 字段 | 形状和语义 |
|---|---|
| `parent_sha256`、`library_sha256` | 两个零维 Unicode 字符串，严格匹配 [banks.csv](../results/banks.csv) |
| `branch_case`、`candidate` | [n] 字符串和 [n] 非负整数，组合键唯一，涵盖四份清单并集的 61 条，可含同基底的其他分支 |
| `B`、`H`、`q` | [d,d]、[n,d,d]、[n,d]，共同正定先验、每分支 Gram 矩阵及右端向量，A 轮 d=192 |
| `scene`、`base`、`units`、`slope` | [m] 场景字符串，每行一个窗口的一种约束，可重复。对应 [m] 有符号余量、[m] 正单位、[m,d] 局部导数 |
| `gram_scene`、`control_gram` | [c] 每个场景一次，集合与 `scene` 一致。至少覆盖全部 218 个旧场景。[c,d,d] 为未使用教师残差权重的标准化命令响应 Gram |

**从现有实现导出。** 参照 [response_rows](../reference/supervision.py) 和 [Problem.value](../reference/selector.py)。用 A 轮所有分支及保留帧共同构建的右奇异基底 V，保持方向、顺序和缩放一致。只导出 61 条时也不能重算一套小基底。将一个分支的决策与命令行展平，记未加权的标准化响应为 X、目标为 y、权重为 alpha。

```python
# X [rows, raw_dim], V [raw_dim, d], y and alpha [rows]
J = X @ V
root_weight = np.sqrt(alpha)
A = root_weight[:, None] * J
target = root_weight * y
H_i = A.T @ A
q_i = A.T @ target
# B = retention(anchors, n=46, ridge=1., strength=.6, weights=original_weights)
```

先核对历史 L/J 两组解和原求解器在相同坐标下的结果，检查训练分支摘要和矩阵顺序。共同先验只加一次。不要用代理估计的修复值做源场景通过判据。

**旧场景探针的建议实现。** 以下为预先固定的低成本物理近似，需服务器用已有场景几何、车辆动力学和原始特征导出。代码中的 `forecast` 接受导数结果，不会自行访问仿真器。

1. 取每场 A 库父模型原存的四个锚点。先固定参与的决策、噪声种子、可用 tick、坐标系、边界算法及缺失处理。每个有效锚点求未加权 `J = X @ V`，形状 [11,d]。`X` 已按命令单位归一化，不能再除一次。令 W 为 `drift.py` 中按有效位归一的对角权重，`control_gram` 为每场各帧 `J.T @ W @ J` 的均值。若只保存了加权矩阵，请从原特征重算。被置零的行不应靠除微小权重还原。
2. 第一版建议固定对手车未来姿态，按父模型实际初态，用服务器车辆模型只向前推有效的 5 tick。将车身到可行驶域边界、到其他车身的有符号最小间隙分成两种约束，正数为安全，穿透为负，单位预设各 1 米。无其他车的窗口跳过车间隙。所有场景使用同一零点定义和同一单位。若另外增加进度约束，要在冻结前定义目标进度阈值并单列为扩展模型。几何版对超时、交互让行和后续重规划的覆盖有限。
3. 对每个边界函数 f，在父模型命令 u 上用中心差分。第 j 维步长预定为 $0.05s_j$，$s_j$ 为该维命令单位。使用与实际相同的饱和约束，扰动后从同一初态重算短窗。`base=f(u)`，`slope=(df/du * s) @ J`。若动力学只用转向和纵向命令，期望速度列导数为零，不能再加一遍速度影响。有效掩码外导数为零。记录最近障碍切换、符号跳变和饱和比例，用半步作数值敏感性检查。严格条件下不能以学生是否失败决定保留哪一行。
4. 每个旧场景至少一条有效边界，按窗口与约束堆叠。缺几何时先标记 H3 输入不完整，不填虚构余量。`--scale 1` 对所有组合相同，若需校准只能使用独立数据并在读新结果前锁定。`forecast.csv`、`response.npz`、`freeze.json` 为输出。另存导出程序版本、基底、窗口与矩阵清单的摘要。评分时检查预测表与配方散列，服务器还需确认数据来源和冻结时间。

## 固定观测 ROWS 及命令缓存

每行一个 JSON 对象。将 [prepare_input](../../plugin/edge_adapter.py) 返回的图像立即复制到按场景与帧区分的持久文件，它的临时 `images.npy` 会被覆盖。复用完全相同的图像、导航、位姿、控制器上下文和种子列表，先做一帧同头重复及两噪声测试，核实更换噪声确实生效。订正上游元数据后须重新生成全部配对数据。

| 字段 | 约定 |
|---|---|
| `scene`、`group`、`frame` | case 字符串，`source/keep/control` 三选一，整数决策帧 8+5k，场景与帧唯一 |
| `rgb`、`ids`、`ts` | 相对 JSONL 的路径或绝对路径。RGB 为 uint8 [M,H,W,3] 的 NPY，摄像头编号与时间戳为长度 M 的整型数组。原插件 M=22，顺序为 0、1、2、3、5、6，时间戳沿用插件记录 |
| `hist`、`nav` | [20,3] 世界坐标 x、y、偏航角及非空导航字符串。`edge_io.pack` 负责转到局部坐标 |
| `ctx` | 长度 41。初始转向角、5 组父模型局部前向位置/左向位置/航向/速度、5 组转向和纵向命令、5 个有效掩码、5 个目标速度。`ctx[31:36]` 必须为非空连续有效前缀。仅用于固定状态跟踪，绝不输入策略 |

`probes.csv` 先隔离源场、历史四场及 c019 所在 drive，再按匿名 drive 与 case 的固定摘要顺序抽校准及复核批次。`calibrate` 32 场用 `control`，`reserve` 2 场与校准同 drive，仅纳入全量描述。`audit32` 和 `audit_rest` 共 184 场用 `keep`。首批取 `source` 加 `calibrate`，后续复核取 `audit32`，完整复核取两组 audit。批次之间保存帧表和噪声版本。`group` 的 `control` 仅在偏移探针出现。

GPU 入口用仓库 [install_head](../../evaluate.py) 读取每个 `.pt` 及同名 `.json`，核验 `sha256`。使用 `WE_MODEL`、同一 VLM、文本种子等于帧号、每次独立 FM generator，核对生成 token 摘要。原生输出取 [前向,左向]，固定状态 [lqr](../reference/supervision.py) 输出速度、归一化右转和纵向命令。第一次在服务器执行时对比原生相同种子的轨迹和控制单位。相同文本不能证明采样器确实使用了指定噪声，可用插桩对照初始噪声摘要。

已有相同协议的缓存可直接提供 NPZ。`commands` 浮点 [3,N,K,11]，依次父模型、A、B，K 至少 2，填充位也须有限。`mask` 为 [N,5]，`scene`、`group`、`frame` 为 [N]，`noise_seed` 为 K 个互异非负整数，`arm` 与 `head_sha256` 各为三个字符串，`order_seed` 是非负整数标量，`probe_sha256` 为历史与图像摘要标量。采样器另存 `text_sha256`。分析程序无法从命令缓存还原随机流或证明输入真的配对，复核日志时需核对原始清单。

## 仅新增两格的 FRESH

```csv
case,plan,train_seed,success,termination,contacts,ds,head_sha256,assignment_digest
```

`plan` 只接受 G01、G10。每个训练顺序每格 280 行，`success` 为 0/1，`termination` 为原始终止类型，`contacts` 为非负整数，`ds` 在 0 到 100。任务内权重摘要一致，任务间唯一，摘要均为 64 位小写十六进制。`assemble` 自动加入已登记父模型、G00 和 G11。仅适用于原评测种子 0 同一口径的单次结果。程序校验清单、摘要格式、覆盖和重复行，不能从 CSV 证明实际执行的权重、仿真版本或无回退。

## 完整配对表

自行重训或复评时按背景各写一张表，沿用 `design/cases.csv` 的 case、drive、group。`source/keep/other` 由初始设计固定。相同子集两背景必须完全配对。

```csv
case,drive,group,train_seed,eval_repeat,arm,success,termination,contacts,ds
```

每个 (case, eval_repeat) 一行 `parent`，`train_seed` 空。每个 (case, train_seed, eval_repeat) 各一行 `A` 和 `B`。`eval_repeat` 是非空的配对重放编号，父模型与两臂必须一致。背景 0 的 A/B 对应 G00/G01，背景 1 对应 G10/G11。完整全量表与复评子表分开，后者含父模型及各臂同场首评和复评。先保存每个头与每次运行的独立清单，再提交 CSV。`outcomes` 和 `assess` 不负责校验自建表的权重身份。
