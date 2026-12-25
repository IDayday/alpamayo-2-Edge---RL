# P8 选择器与 P9 动作对照的固定定义

[方案](README.md) · [服务器执行单](SERVER_TASK.md)

只实现这里定义的训练前运算和训练时的原生输出。不得读学生评测分数来调整候选或参数。规则并列时保留并列标志，按原 #14、原 #12、其后按 mix ID 字典序处理。P9 其他场景的并列仅记 tie。

## 1. 同坐标构造响应矩阵

1. 复用 Y/study/main/proxy.pt 内 A、y、alpha、lengths、keys，优先读取同一旧 A 库已保存的投影基 V。若缺 V，只取 [basis384.py](../../h2h3/stage15/results/scripts/basis384.py) 的矩阵计算，在原库上令 U 为 sqrt(alpha) 逐行乘原 Jacobian 后堆叠的矩阵，取 UᵀU 最大的 192 个特征向量作为列。不要运行该脚本。这个旧基仅是公共坐标，沿用原库离线表征，不做未见数据声明。
2. [response_rows](../../reference/supervision.py) 用同一 RC102 的 native、feature、state 和新轨迹 ctx 构造原维度响应、目标和 alpha。对于分支 i，将按 sqrt(alpha) 加权的响应右乘 V 后展平为 Xᵢ，目标同权展平为 yᵢ。已投影、已加权的矩阵不能重复投影或加权。A、B 和保留帧统一尺度，按 [ALGORITHM.md](../../ALGORITHM.md) 采用前序 0.12、首个修正帧乘 2.2、后缀衰减 47 tick、有效拍掩码和原可靠性。抽样后的真实训练使用 alpha/mass。
3. 对每个保留场景先求其整场加权 Gram，再按场景等权求均值 G。P8 从 A 的原保留池排除 [12 个探针](../results/plan/keep.csv) 以及 d06、d17、d31、d16、d33、d35。P9 另排除 d42、d08、d30。使用同一阶段的 G 评估所有候选，不能依某臂重建。两场 R = I + 1.2 G。复用原坐标和缓存，不能直接搬 46 场的已汇总先验。

## 2. 两场配对求解

对固定一对 A、B，令 i 为任意一方。使用双精度解 192 维线性系统，保留常数项。下面的单训解仅是小矩阵代理，不训练额外神经网络。

```text
H_i = X_iᵀ X_i + R / 2
q_i = X_iᵀ y_i
c_i = y_iᵀ y_i
f_i(w) = wᵀ H_i w − 2 q_iᵀ w + c_i
w_i = solve(H_i, q_i)
g_i = q_iᵀ w_i
w_J = solve(H_A + H_B, q_A + q_B)
J(w) = f_A(w) + f_B(w)
D_i(w) = (wᵀ H_i w − 2 q_iᵀ w + g_i) / g_i
```

- M0 在原两条 B 上按最小 J(w_J) 选择，等价于 [selector.Problem.value](../../reference/selector.py) 使用两场公共 R。记该搭档的 M0 解为 w₀。固定保留上限 b = w₀ᵀG w₀、更新上限 r² = w₀ᵀw₀。不同搭档各用自己的上限。约束是 wᵀG w ≤ b 与 wᵀw ≤ r²。M0 自身可行。M1/M2/M3 都受同样限制，不按真实测试表现调预算。
- M2 在扩展菜单的每一个 B 上求同一 J 的受限最小值，再取最小者。无约束解满足预算时直接用。超预算时解受限问题，不能仅丢弃这一候选。
- M1、M3 分别在原、扩展菜单求最小 t + 0.05(D_A + D_B)，约束 t ≥ D_A、t ≥ D_B 及上面的两个预算。每个菜单中枚举 B，记录每对的求解状态。若 gᵢ ≤ 10⁻⁸ × max(1,cᵢ)，标 weak_gain，该侧固定采用 fᵢ(w)/max(cᵢ,10⁻⁸) 的绝对残差尺度，避免把没有可学收益解释为零冲突。原 J 始终保留。
- 实现可用服务器已有的凸二次约束求解器，或 scipy.optimize.minimize(method="SLSQP") + 解析导数。用 w=0、t=max(D_A(0),D_B(0)) 初始化，梯度为 2(Hᵢw−qᵢ)，D 按分母缩放。用相同的数值容差 1e−8、最多 300 次迭代。可在同一设置下用另一求解器处理数值异常。差值 ≤1e−8 视为平局。无法完成求解时记 solver_error 并保留受影响的方法缺失，不能伪装成另一个选择器。
- P9 在 C1/C2 上只做原 J，不使用 P8 新示范。J 的分数属于求解过程的原始产物，不能拿代理解 w 改写实际训练初始权重。

P8 输出 selector_rows.csv，列为 a、method、b、menu、g_a、g_b、weak_a、weak_b、J、D_a、D_b、objective、retention、norm2、b_limit、r2_limit、solver、status、chosen。另输出 choices.csv，列为 a,method,b，通常八行，b 是原分支名或 p8_proposals.csv 的 branch。若同一方法两个菜单一样，允许复用同一优化结果，仍逐行保存选择。训练开始前固定，后续一律使用这张表。

## 3. P9 的动作基线

输入为 [P1/root.csv](../results/P1/root.csv) 与 [P1/measurements.jsonl](../results/P1/measurements.jsonl) 中 mode=root、匹配分支的原始四个 rows，按 [edges.csv](../results/plan/edges.csv) 的 key、x、y 取向。用原有四次抽样，包括重复分位。每行将 target 还原为 5×2，顺序为转向、纵向。按 valid 对五拍等权平均，再对四行等权。使用同一行的 cmd、target_speed 和 speed[0]。保留原始读数和下列前向计算所需的标量，不另跑 P1 全量反传。

| 输出规则 | 对搭档 A 与候选 B 的分数，均取较大 |
|---|---|
| expert_near | −abs(两支的平均专家纵向命令之差) |
| longitudinal | 两支平均纵向残差的乘积，残差为专家 − 父头 |
| speed | 两支速度残差的乘积，每行速度残差为有效目标速度均值 − 该行 speed[0] |
| vector | 两支三维残差向量的余弦。向量为 (平均转向残差/0.085，平均纵向残差/0.15，平均速度残差/0.8) 分别乘 (√0.5，√0.25，√0.25) |
| gradient | ax/√(aa·xx) 或 ay/√(aa·yy)，使用已存 P1 梯度内积及平方范数 |
| joint_J | 仅 C1、C2，原共同响应目标的负最小值 |

原四分位的所有 15 行都记录前五种规则。C1、C2 另用原 A 库整个修正后缀，去掉 before，按原 prob 归一；每决策按十个去噪相位等权，补前四种规则，标 scope=suffix。已有 P4 的 c065 根探针直引，只补 c205、c187 在 root 的缺项。梯度始终标 scope=p1_four，不暗示它是全后缀梯度。零模长记 unavailable，不能把未定义的余弦记作零。输出 key、a、x、y、scope、rule、score_x、score_y、choice、tie、status、source 和分支原始输入量。两种选择都训练，不据规则筛掉其中一个。

## 4. 固定输入观测与闭环来源

- 旧根头与终点的 dense 原始行能复用就写引用。新建头在 50 和 100 步测量，两侧只使用各自有效监督分支，另测原 12 场 × 4 个保留位置。对所有实际采用的分支保留 root 读数。K=1 父缓存、相位 0…9，每相位用 learn.denoising_ids(4,k)，不改训练随机流。旧头无半程数据就留空。
- 联合头另在 48 个保留位置运行固定输入、原生十步 FM，四个成对初始噪声 62001…62004。只改变动作初始噪声，观测、文本条件和生成历史固定。root 只取一次，可用同输入同种子的历史缓存。可移用 [fm15.py](../../h2h3/stage15/results/scripts/fm15.py) 内的采样计算，不运行其旧入口。保留 head、case、frame、seed、cmd、speed、轨迹和有效掩码原值。不能用旋转相位冒充多个初始噪声。固定输入所需私有缓存缺失且无法局部恢复时如实记缺失，不重建整个库。
- 所有最终 full 沿用 [P4–P6 原生设置](../p456/results/scripts/config.json)。0 和 5 帧预热，8 帧首控，0.1 秒一步，每 5 帧重规划，eval_seed=0，帧噪声按原帧号，单轨迹、原生十步、LQR、半反应交通。重复是相同设置下的独立重置。按方法、搭档、训练顺序和重复编号保留配对关系，绝不把同一源回合拆成两个重复。只保存原生输出，不在服务器计算跨方法差值、成功率、漂移汇总或排名。
