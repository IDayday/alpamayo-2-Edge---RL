"""Protocol node handlers. Only the coordinator may append to the ledger."""
from jobs import *
from dispatch import pending,putjob
import archive,freeze,scores
import numpy as np
import collections
def finish(n,result,reason,path):
    write(O/'decisions'/f'{n}.json',dict(outcome=result,reason=reason,evidence=str(path.relative_to(OUT))))
def s1():
    root=OUT/'S1';z=freeze.score();b=z['BASE']
    status='advance' if b else 'unavailable'
    stats=z['stats']
    reasons={'PAD':'只使用第 8 帧真实回放起点。独立参考来自该路段轨迹记录，按原生跟踪器产生五帧命令。反馈用该学生三次自主驾驶的场均分。任务、目标和回报均为适配版本。',
          'CUPID':'Edge 采样接口没有可用的精确轨迹对数密度，原式不可用。CUPID_P 在两端使用同参数点的速度场输出平方均值，回合梯度按时间求和，按正回报加权。缺少完整 64 步动作时不强行填充。',
          'FM':'按有效修复决策的四段中点各取 32 个同场配对的时间和噪声。使用真实执行的 64 步位置与朝向，经原生动作空间换算。有一个必需标签不完整，就不把该菜单作为完整可评分场。',
          'CTRL':'原 A 命令损失，修复段按原条件概率归一。SHORT 取修复决策数的负值。',
          'CENTER':'以实际执行的转向、纵向和速度为冻结标签。配对共享独立动作噪声，用完整校准历史按有效决策平均。PAD_P 只改变回报中心。无差异场保留在分母。',
          'GUARD':'用校准父成功中有原保留输入的命令雅可比，对 CENTER 已选场景过滤，不在其他场补位。整组预测偏移单列。'}
    summary=dict(hypothesis='现有估计在同一起点的成功示范中能形成异于 N 的稳定分配。',
        primary='预定顺序中首个达到 6 场、4 条 drive、分半一致率至少 0.5 的可用方法。',
        metrics=stats,conditions={m:dict(min_cases=6,min_drives=4,min_agreement=.5,met=stats[m]['base_eligible']) for m in scores.BASES},
        BASE=b,SIMPLE=z['SIMPLE'],REF=z['REF'],claim='可区分分配，真实闭环价值待干预。' if b else '没有形成可辨识主比较。',
        limitations='同集按 drive 交叉估计。确定性分半一致不等于对新道路稳定。PAD 为任务适配，CUPID_P 为代理。',
        outcome=status,next='L2、STUDENTS、FACTORS' if b else '按依赖跳过后续训练并结题',
        cost='budget.csv · PROBE',evidence='estimation/estimators.json, estimation/stability.csv, estimation/selection.csv',
        technical=reasons,informative=len(z['information_cases']),informative_drives=len(z['information_drives']))
    write(root/'decision.json',summary)
    report=['# S1　同一学生下的示范估值','',summary['hypothesis'],'',summary['primary'],'',
        '| 方法 | 完整可评分场 | 两半共同可比场 | 两半首选一致 | 替换场 | 来源组 | 通过 BASE 门 |',
        '|---|---:|---:|---:|---:|---:|---|']
    for m,r in stats.items():
        match=f"{r['agreement']:.1%}" if r['agreement'] is not None else '不可得'
        report.append(f"| {m} | {r['scorable']} | {r['halves_common']} | {match} | {r['replaced']} | {r['drives']} | {'是' if r['base_eligible'] else '否'} |")
    report+=['',f"64 个校准场景中，{summary['informative']} 场、{summary['informative_drives']} 条来源记录有回报差异及非零行为梯度。最低要求为 8 场和 4 条记录。",
       '',f"主基线为 {b or '不可用'}，简单对照为 {z['SIMPLE'] or '不可用'}，额外方法对照为 {z['REF'] or '不可用'}。",
       '',summary['claim'],summary['limitations'],'','## 估计口径','',
       '用冻结学生实际训练的末五层、末端归一化与输出投影求梯度。按原抽样概率积分，四个去噪相位的十种轮转等权。所有估计使用同一个 512 维高斯投影。几何为目标折以外 N 与保持决策的 5∶3 加权二阶矩，加入相对迹 0.01 的岭项。反馈、几何和分半复算均排除目标折。','']
    report += [f"- **{k}**　{v}" for k,v in reasons.items()]
    report+=['','## 登记','',f"首选和回退见 [分配表](estimation/selection.csv)，关联与覆盖见 [稳定性](estimation/stability.csv)。CAL 只用于估值。下一步为 {summary['next']}。"]
    (root/'REPORT.md').write_text('\n'.join(report)+'\n')
    finish('S1',status,f"主基线 {b} 达到预设可辨识门槛。" if b else summary['claim'],root/'decision.json')
def probes(n):
    h='A' if n=='PROBE' else 'B'
    root=OUT/('S1' if h=='A' else 'S4')
    dest=root/'calibration'
    episodes=archive.export(n,dest)
    skipped=[]
    for j in episodes:
        path=archive.origin(js(O/'native'/j['job']/'result.json'))
        if not (path/'tangents.json').exists():skipped.append(j['job'])
    if skipped:raise RuntimeError('Unresolved gradient histories '+str(skipped))
    registry=dest/'capture.json'
    write(registry,dict(parent=h,episodes=len(episodes),retained_inputs='private lossless unique camera/time arrays with history, nav, seed and executed actions',
        scenarios=64,behavior='mean valid controls per rollout',offsets=[0,44017,88031],
        attempts='resources.csv includes startup interruptions. No scored outcome was retried.',
        replay='Cached camera and action records only. Three-component native control tuples supply the two A loss commands.',
        reused='A candidate demonstration histories, native features, keep inputs, and original parent baseline',
        new='Calibration observations were required because historical plans lacked full per-decision input and independent probe records.'))
    if h=='B':
        scores.Score('B').run()
        registry=root/'estimation/estimators.json'
    finish(n,'done',f"{h} 完成校准、行为梯度和固定菜单计算。",registry)
def run(n):
    if n in ('PROBE','STUDENTS'):probes(n)
    elif n=='SCORES':
        scores.Score('A').run()
        finish(n,'done','已按折冻结分数、稳定性和匹配随机流。',OUT/'S1/estimation/estimators.json')
    elif n=='S1':s1()
    elif n in ('L2','L3'):
        d=freeze.s2() if n=='L2' else freeze.s3()
        finish(n,'done',f"{n} 已冻结配方、方向、别名和分块评测。",d/'design.json')
    elif n in ('E2','E3','E4','E5','E6'):
        freeze.execution(n)
        q=O/'queue'/n
        _,done,_=pending()
        if any(x.stem not in done for x in q.glob('*.json')):return
        d=OUT/('S'+n[1:])
        archive.train_export(n,d/'training')
        if n!='E6':
            from analyze import panel
            execution=archive.export(n,d/'native')
            panel(int(n[1:]),execution)
            finish(n,'done','已归档训练、原生面板和配对估计。',d/'analysis/contrasts.json')
        else:finish(n,'done','训练端点已封存，进入外域复核。',d/'training/checkpoints.csv')
    elif n in ('S2','S3','S4','S5'):
        import adjudicate
        outcome,why,path=adjudicate.decision(int(n[1:]))
        finish(n,outcome,why,path)
    elif n in ('FACTORS','L4','L5'):
        import mechanism
        result=mechanism.step(n)
        if result:finish(n,*result)
    else:
        import conclusion
        result=conclusion.step(n)
        if result:finish(n,*result)
if __name__=='__main__':run(sys.argv[1])
