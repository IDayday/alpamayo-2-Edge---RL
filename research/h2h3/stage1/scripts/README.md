# 复算与归档接口

## 公开数据

使用 Python 3.11 以上和 NumPy。从仓库根目录运行，输出目录必须尚不存在。

```bash
python3 -m research.h2h3.stage1.recompute --out runs/stage1-replay
```

`check_frozen.py` 直接从 872 个归一化控制方向及 1,738 个余量增量还原幅度、最差余量、符号和等幅基线。原缓存的 872 个控制窗口均具有五个有效 tick。该检查覆盖 436 行预报。192 维解本身依赖私有候选响应和保留矩阵，公开复核从求解后的充分统计量起步。服务器上可按 [INPUTS](../../INPUTS.md) 从头重新求解。

`recompute.py` 调用原始 `drift`、`assemble`、`outcomes` 和 `assess`，输入来自相邻的设计、训练、冻结、动作、逐场和诊断文件。历史真值只从 [原始结果](../../../results/navsafe.csv) 读取。`tables_h.py` 生成图表和事后诊断。指定 `--drift-only` 可在不读新闭环得分的条件下核验预报、噪声分半和检查点匹配。各阶段输出目录禁止覆盖。

- 原始控制数组以 `commands[模型, 帧, 噪声, 控制]` 存储。`match.npz` 和 `auditmatch.npz` 为加测检查点，`cmd` 的前两个轴依次为帧、模型。控制序列的物理单位见 [方法](../METHODS.md)。
- `scores/fresh.csv` 的每行是一组模型在一个场景的首评。`scores/repeats.csv` 的每行是事先选定场景的一次额外评测。配对表不以重复成绩替换首评。`episode_sha` 和 `trajectory_sha` 指向服务器保留的原生文件散列。
- `diagnostics/mechanism.csv` 使用训练后的投影和固定输入行为。`measured_action_at_two` 依旧经过局部余量近似，不能解释为实际闭环净空。`action_vs_outcome.csv` 将这些事后诊断与首评成败差连接。
- `observed` 为 B 严格成功减 A 严格成功，正数偏向 B。`effects.csv` 的 `delta_pp` 为 B 退化率减 A 退化率，正数偏向 A。`variation.csv` 对不同训练顺序、同权重复以及同顺序替换单独计数。

## 服务器复现实验需要的条件

以下脚本保留实际接入逻辑，依赖有权访问的 A 轮档案和 NavSafe 资产。已去除主机映射、身份值和私有启动目录。公开仓库不含原始训练器、模型和仿真服务。用默认 `train.sh` 无法复现本实验。对已封存运行只读复核，重新执行要使用新的独立目录。

1. 令 `O` 指向独立运行目录，`R` 为其 `source` 仓库，`CODE` 为 `O/code` 下的适配器，`Y` 为 A 轮档案，`P` 为原生推理入口目录，`OFF` 为 NavSafe 源树。将代码目录、研究仓库、A 轮模块、推理模块和仿真源码加入 Python 搜索路径。A 轮 `base` 模块负责提供父模型 M、场景映射、读写函数和原路径。核对 `frozen_predictions/provenance.json`、`audit/base_files.sha256` 及训练配置的摘要。
2. 将 `python3 -m research.h2h3 --out "$O/protocol"` 导出的分配作为唯一选择。`audit_h.py` 导出新格配置并比较采样槽。`history_h.py` 校验历史原始闭环。`stage_h.py` 将所需特征分片校验并暂存。`basis_h.py` 复核响应与 Gram，`probes_h.py` 生成输入、帧和复评清单。
3. `recover.py` 接受 CPU 并发数，调用 `geo.sh` 和 `geo_capture.py` 在原父模型计划上回放。`margins.py` 生成短窗几何。`freeze_h.py` 执行原生预测、校验并写两份只读副本。切勿在已有预测或训练的目录重建冻结记录。
4. `fit.sh` 与 `fit_h.py` 仅对获授权设备及容器标识运行，分别给 G01、G10 两个进程。入口要求两份预测清单、分配及训练代码与本次封存一致。实际运行用原始脚本，公开副本经过格式化，二者不能交叉核验文件散列。
5. `pilot.sh`、`fm.sh`、`fm_h.py` 和 `compile_fm.py` 生成固定输入观测。`match_h.py` 运行检查点诊断并锁定偏移。`updates_h.py` 和 `mechanism_h.py` 生成事后分析。定向补测只用于诊断。
6. `evaluation_h.py` 接受 `full G01`、`full G10` 或 `repeat 组名`。由本地调度器核实授权身份，传入 `AUTHORIZED_UID`、`AUTHORIZED_HOST`、`RANK_LABEL`、`TEMPLATE_GLOB`、`TEMPLATE_HOST`、`WE_MODEL`、`CUDA_VISIBLE_DEVICES`、`EDGE_PORT_BASE` 及 `LANES_PER_GPU`。模板启动脚本内的路径应与部署一致。各进程在共享目录用文件锁领取未完成回合。`scores_h.py` 和 `execution_h.py` 在所有回合完成后调用原审计器并导出分析数据。

保留 CPU 轨迹重建、训练和原生评测的接口便于档案持有者复核。公开的逐场统计复算不调用这些服务。
