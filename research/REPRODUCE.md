# 复核范围和命令

在仓库根目录执行。建议 Python 3.12，统计只需要 NumPy，选择器另需 SciPy 和 NetworkX，命令监督另需 PyTorch。第一批在 Python 3.12、NumPy 2.2.6、SciPy 1.17.0 和 NetworkX 3.6.1 下检查过。

```bash
python -m pip install numpy scipy networkx torch
python -m research.reference.report
python -m research.reference.example
python -m research.reference.interventions
python -m research.reference.probes
python -m unittest discover -s research/tests -v
```

1. [report.py](reference/report.py) 加载逐场表，检查一场一行、日志与驾驶组配对、折间隔离，重算分数和区间。第一轮三个顺序的配对均值差应为 **+1.6231**，按驾驶记录重采样的区间约 **[+0.7569, +2.4731]**。
2. [example.py](reference/example.py) 运行可枚举的四场合成问题。在所有专家都合格的前提下，L、T、P、B 各为 0.22222222，J 为 0.07407407。程序枚举比较最优值，另用[矩阵检验](reference/certificate.py)检查结果。这是理论反例，不含真实驾驶数据。
3. [自动测试](tests/) 覆盖重拟合恒等式、混合正负边的图割提议、缺角组合、有限问题的认证与拒绝、控制器损失、梯度裁剪和配对结果。

4. [interventions.py](reference/interventions.py) 从匿名行复算匹配、反转、逐场控制误差和固定响应下的预算对照。C 应得到 693 对、46 对官方成败差异、210 组四格对照。
5. [probes.py](reference/probes.py) 枚举理论附录中 16 种结果表，两个选择都开放和只开放一项的极限确定性因子为 4 和 12/11。函数 `query(problem, blocks, ask)` 在小规模问题上精确枚举单步放松的可行解和乐观解。`blocks[b][j]` 给出分支 b 决策 j 覆盖的残差行，`ask(b,j)` 返回此次仿真是否合格。该接口保留所有未询问分支的零放松方案。

## 接入其他学生或自有分支库

[selector.py](reference/selector.py) 的 `Branch(case,time,program,A,y)` 接收完整分支。每个 $A$ 形状为 `[m, d]`，$y$ 为 `[m]`，$m$ 可不同，$d$ 必须相同。所有分支使用同一响应基底。时刻单位只需在同场内一致。程序使用相对切换时间与专家身份组成的元组。拼接时不要混淆相同时间、不同历史的目标。

```python
from research.reference.example import menu
from research.reference.certificate import certify

problem = menu(n=4)
chosen = problem.optimize("J")
cost, response, normal_matrix = problem.value(chosen)
witness = certify(problem, chosen, label="J")
print(cost, witness.closed)
```

对真实数据，先用 `retention(anchors, n)` 生成先验矩阵，再传给 `Problem(branches, B)`。每个 anchor 代表一个原成功场景的加权响应行。`optimize` 可接收 L、T、P、B、J，返回顺序与 `problem.cases` 对齐的分支下标。`certify` 只报告小规模充分条件，预算耗尽时返回未证实。

[supervision.py](reference/supervision.py) 实现原生动作积分、五个 tick 的局部跟踪、目标和响应构造、缓存去噪更新与损失。`ctx` 的 41 个数依次为初始转向角、五组局部位置与航向速度、五组转向与纵向命令、五个有效掩码和五个目标速度。响应构造后先同时乘以权重平方根，再在每轮所有候选与保留行堆叠的矩阵上求右奇异子空间，保留前 192 个方向。`losses` 的 `weight` 取每样本权重，未配置时传全 1。这里的数据接口属于训练，禁止把 `ctx` 送入评测模型。

## 能复核什么

运行 `python -m research.reference.learning` 可从逐场误差复算同一示范与事后重选的差距。`python -m research.reference.margins` 复现三方向反例与临界初始代价。两者只依赖 NumPy。详见[可学习性分析](LEARNABILITY.md)。

- 表中分数、配对差、组内区间、候选改动数和实际专家组合可以直接复算。大库证书随附覆盖计数与校验摘要。实现对内部数据的 14 个选择问题重新求解，539 个分支索引均与原记录一致。
- 没有上传模型权重、NavSafe 资产、真实相机或仿真状态、原始候选响应矩阵和内部集群启动器。完整训练需要原有模拟器、教师检查点和重新采集的响应。现有 `train.sh` 仍启动原始 R-CSD 默认流程。
- [recipe.json](recipe.json) 是实验配置记录。它描述本研究使用的参数，不会自动覆盖仓库默认配置。第三轮扩展搜索、完整神经网络训练及模拟器调度需要本地集成。
