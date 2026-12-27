"""Locked gates. Stage evidence and downstream eligibility are separate fields."""
from jobs import *
import numpy as np
from freeze import score
from analyze import ORDERS
TITLES={2:'匹配随机、最近分支和训练机会成本',3:'场内中心化和能力保持',4:'双学生交叉',5:'示范可学性的配对机制干预'}
def recovery(stage):
    b=read(OUT/'budget.csv')
    return [x for x in b if x['node'] in ['E'+str(stage), 'L'+str(stage)]]
def decision(s):
    root=OUT/f'S{s}';a=root/'analysis';d=root/'frozen'
    design=js(d/'design.json');settings=design['conditions']
    tests=js(a/'contrasts.json');means=js(a/'means.json')
    owners={r['logical']:r['physical'] for r in read(d/'aliases.csv')}
    name=lambda x,y:x+'_vs_'+y
    def pair(x,y):return tests.get(name(x,y))
    def delta(x,y):return pair(x,y)['mean']['ds']
    def safe(x,y):
        r=pair(x,y)['mean'];return r['strict']>=0 and r['fault']<=0
    def gate(x,y,field='lead'):
        r=pair(x,y)
        return bool(r and r['distinct'] and r[field])
    def reverse(keys):
        return any(tests[k]['distinct'] and tests[k]['consistently_reversed'] for k in keys if k in tests)
    def label(ok,against=False):return 'advance' if ok else 'negative' if against else 'inconclusive'
    paths=[];notes=[];extra={};criteria={}
    limitations=['280 场都在历史开发库中。整组重采样与逐组删除描述道路构成敏感性，两个训练顺序不足以估计全部训练方差。',
        '一次替换涉及一组示范。配对能检验整套分配，不能识别组内单条示范的因果效应。']
    if s==2:
        hypothesis='在固定训练预算下，主估计器优于同场匹配随机和原最近分支。'
        primary='BASE 相对两份匹配随机均值和 N 均稳定领先，对每份随机平均差也均为正。'
        paths=['BASE_random','BASE_vs_RAND1','BASE_vs_RAND2','BASE_N','BASE_AMOUNT','N_AMOUNT','BASE_vs_MIX']
        criteria=dict(random_resolvable=not settings['indistinguishable_random'],
             random_mean_L=tests['BASE_random']['lead'],random1_positive=delta('BASE','RAND1')>0,
             random2_positive=delta('BASE','RAND2')>0,N_L=gate('BASE','N'))
        ok=all(criteria.values())
        # Against each individual draw the required direction concerns DS only.
        # Strict and fault directions are joint gates against N and the random mean.
        individual_reversal=any(all(tests[k]['orders'][o]['ds']<0 for o in ORDERS)
                                for k in ('BASE_vs_RAND1','BASE_vs_RAND2'))
        outcome=label(ok,criteria['random_resolvable'] and
            (reverse(['BASE_random','BASE_N']) or individual_reversal))
        claim='主基线通过两个反事实的联合门槛。' if ok else (
             '对随机选择有稳定优势，尚不足以证明应替换最近示范。' if criteria['random_mean_L'] and criteria['random_resolvable']
             else '未建立主估计器同时优于匹配随机和最近示范的证据。')
        next0='沿用 S1 预定修正进入 L3，不追加搜索。'
        for m in ('BASE','N'):
            v=pair(m,'AMOUNT')
            notes.append(f"{m} 相对回填的平均 DS 差为 {v['mean']['ds']:+.3f}，稳定领先门{'通过' if v['lead'] else '未通过'}。该比较衡量受影响修复槽的机会成本。")
        notes.append('MIX 沿用每场的机会权重，并在修复槽内抽完整分支，构成等预算的多解对照。')
        randoms=read(OUT/'S1/estimation/random_matches.csv')
        for m in ('RAND1','RAND2'):
            use=[r for r in randoms if r['arm']==m]
            dif=lambda k:float(np.mean([float(r[k]) for r in use]))
            notes.append(f"{m} 在 {len(use)} 个置换场中与 BASE 选中相同示范 {sum(int(r['same']) for r in use)} 场。平均绝对差为 {dif('decision_gap'):.2f} 个决策、{dif('start_gap'):.2f} 帧、{dif('distance_gap'):.5g} 个初始距离单位。")
        if owners.get('SIMPLE')==owners['BASE']:
            limitations.append('SIMPLE 和 BASE 是同一套分配，其配对差值在定义上为零。没有独立的简单臂增量检验。')
    elif s==3:
        hypothesis='消除场景平均难度有助于选择示范，预测动作偏移约束可以减少原有能力损失。'
        primary='CENTER 对 PAD_P 和 N 均过稳定领先门，保持检验单独判定。'
        paths=['CENTER_PAD_P','CENTER_N','GUARD_CENTER','CENTER_vs_BASE','CENTER_vs_REF','CENTER_vs_SIMPLE','PAD_P_vs_N','BASE_vs_N','BASE_vs_MIX']
        center=gate('CENTER','PAD_P') and gate('CENTER','N')
        g=pair('GUARD','CENTER')
        guard_criteria=dict(distinct=bool(g and g['distinct']),no_extra_loss=bool(g and all(g['transition'][o]['lost']<=0 for o in ORDERS)),
           three_saved=bool(g and g['transition']['mean']['lost']<=-3),
           no_fewer_repairs=bool(g and all(g['transition'][o]['repair']>=0 for o in ORDERS)),direction=gate('GUARD','CENTER','direction'))
        keep=all(guard_criteria.values())
        criteria=dict(center_vs_global=gate('CENTER','PAD_P'),center_vs_nearest=gate('CENTER','N'),
                      center_primary=center,guard=guard_criteria)
        candidates={};seen=set();winner=None
        for arm in settings['order']:
            if arm not in owners or owners[arm] in seen:continue
            seen.add(owners[arm])
            conditions=dict(N_L=gate(arm,'N'),MIX_D=gate(arm,'MIX','direction'),guard_if_required=arm!='GUARD' or keep)
            for ref in ('SIMPLE','BASE'):
                if ref in owners and owners[ref]!=owners[arm]:
                    conditions[ref+'_noninferior_observed']=delta(arm,ref)>=0 and safe(arm,ref)
            candidates[arm]=dict(gates=conditions,eligible=all(conditions.values()))
            if winner is None and all(conditions.values()):winner=arm
            for ref in ('N','MIX','BASE','SIMPLE'):
                if ref!=arm and ref in owners:paths.append(name(arm,ref))
        signal=design['labels'][winner] if winner else design['labels']['BASE']
        contrast_available=pair('CENTER','PAD_P') and pair('CENTER','PAD_P')['distinct']
        outcome=label(winner is not None, bool(contrast_available and reverse(paths[:2])))
        claim=('场内中心化通过主检验。' if center else '场内中心化未通过联合主检验。' if contrast_available else '未形成可分辨的中心化主检验。')
        claim+=('保持约束通过预定检验。' if keep else '保持约束未通过预定检验。' if g and g['distinct'] else '保持效应不可区分。')
        if g and g['transition']['mean']['lost']<0 and g['transition']['mean']['repair']<0:
            notes.append('约束伴随更少丢失和更少修复，观察到取舍。')
        extra=dict(W=winner,W_method=signal if winner else None,diagnostic_method=signal,eligible_for_test=bool(winner),
                   guard_supported=keep,center_supported=center,application=candidates,references=design['labels'])
        next0=f'按 {winner}（{signal}）继续交叉、机制与应用准备。' if winner else f'交叉和机制沿用诊断基线 {signal}。外评保持封闭。'
        for arm,item in settings.get('eligibility',{}).items():
            status='入组' if item['included'] else '只作估值记录'
            match=f"{item['agreement']:.1%}" if item['agreement'] is not None else '不可得'
            notes.append(f"{arm} 的两半一致率为 {match}，按 50% 门槛及校准有效性条件{status}。")
        if 'CENTER' not in owners:
            limitations.append('CENTER 没有独立终点。无法比较场内与全局中心化，也无法把 GUARD 对其他参照的差异归因于保持筛选。')
        other=js(a/'using_E2_for_references.json')
        changes=[k for k,v in other.items() if np.sign(v['mean']['ds'])!=np.sign(tests[k]['mean']['ds']) and '_vs_' in k]
        notes.append(f"代入旧批参照后，有 {len(changes)} 个有向对比的平均差符号改变。主判断只用当批配对。")
        extra['substitution_changed_signs']=changes
        if not center:limitations.append('应用资格单列。即使有方法获得后续资格，也不自动支持中心化主张。')
    elif s==4:
        hypothesis='同一教师菜单在不同参数点需要不同分配。'
        primary='两名学生的自身方案在两顺序均占优，交互 I 过 L，且各自对 N 无平均 DS 或安全损失。'
        paths=['AA_vs_AB','BB_vs_BA','interaction','AA_vs_NA','BB_vs_NB']
        criteria={k:all(tests[k]['orders'][o]['ds']>0 for o in ORDERS) for k in paths[:2]}
        criteria.update(I_L=tests['interaction']['lead'],A_N_ok=delta('AA','NA')>=0 and safe('AA','NA'),
                        B_N_ok=delta('BB','NB')>=0 and safe('BB','NB'))
        ok=all(criteria.values())
        outcome=label(ok,any(all(tests[k]['orders'][o]['ds']<0 for o in ORDERS) for k in paths[:2]) or reverse(['interaction']))
        general=(gate('AA','AB') and gate('BA','BB')) or (gate('AB','AA') and gate('BB','BA'))
        claim='在两个既定能力阶段支持学生特异性。' if ok else ('同一分配在两学生上稳定占优，支持通用质量解释。' if general else '未建立两位学生均从各自分配获益的证据。')
        limitations.append('B 是在 A 库接受过监督的历史 joint，两者是同架构不同学习阶段。')
        next0='保留 S3 冻结决定，等待并行节点汇合。'
    else:
        hypothesis='在固定介入时间、教师分数和相近长度、距离下，较低机制量更易转化为能力。'
        primary='GOOD 对 BAD 稳定领先且两顺序新增修复数均不低。'
        paths=['GOOD_vs_BAD'];v=tests[paths[0]]
        criteria=dict(heldout=settings['manipulation'],L=v['lead'],repairs=all(v['transition'][o]['repair']>=0 for o in ORDERS))
        ok=all(criteria.values());outcome=label(ok,reverse(paths) or all(v['transition'][o]['repair']<0 for o in ORDERS))
        extra['captured']=bool(ok and settings['W_all'] and settings['W_agreement']>=2/3 and settings['application_eligible'])
        claim='预定因素的筛选干预得到支持。' if ok else '尚不能把该因素用于可靠区分示范教学价值。'
        limitations.append('同场匹配仍可能伴随未控差异，不能证明机制唯一。')
        next0='不切换机制，沿用 S3 冻结资格。'
    paths=list(dict.fromkeys(k for k in paths if k in tests))
    data=dict(hypothesis=hypothesis,primary=primary,metrics={k:tests[k] for k in paths},conditions=criteria,
        claim=claim,limitations=limitations,outcome=outcome,next=next0,cost=recovery(s),
        evidence=['analysis/contrasts.json','analysis/paired_strata.csv','analysis/strata.csv','analysis/panel_rows.csv','native/episodes.csv'],
        technical='正式配对均来自完整原生记录。任务启动与故障恢复单列在资源台账。',**extra)
    write(root/'decision.json',data)
    text=[f"# S{s}　{TITLES[s]}",'','预登记假设为'+hypothesis,'','预设判据要求'+primary,'',claim,'','## 原生终点与转移','',
        '| 臂 | DS | 成功 | 严格 | 责任接触 | 修复 | 丢失 | 保持 | 未修复 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for m,r in means.items():
        text.append(f"| {m} | {r['score']:.3f} | "+' | '.join(f"{r[k]:.1f}" for k in ('success','strict','fault','repair','lost','held','unrepaired'))+' |')
    text+=['','各场等权，两个顺序等权。计数字段报告每个顺序的平均场数。','','## 预定配对','',
        '| 比较 | 51 | 52 | ΔDS | 95% 区间 | 逐组删除 | Δ严格 | Δ责任 | Δ修复 | Δ丢失 | L |',
        '|---|---:|---:|---:|---|---|---:|---:|---:|---:|---|']
    for k in paths:
        z=tests[k];r=z['mean'];t=z['transition']['mean']
        fmt=lambda x:' 至 '.join(f'{v:+.3f}' for v in x)
        text.append(f"| {k} | {z['orders'][ORDERS[0]]['ds']:+.3f} | {z['orders'][ORDERS[1]]['ds']:+.3f} | {r['ds']:+.3f} | {fmt(z['interval'])} | {fmt(z['delete_one'])} | {r['strict']:+.1f} | {r['fault']:+.1f} | {t['repair']:+.1f} | {t['lost']:+.1f} | {'通过' if z['lead'] else '未通过'} |")
    text+=['','51 和 52 分别是 1222251 与 1222252。区间按 43 条 drive 整组重采样 20,000 次，逐组删除不改变配对。L 的全部必要条件、0.5 和 1.5 敏感性、净成功和修复保持检验见[配对表](analysis/contrasts.json)。',
       '',*notes,'','## 证据边界与决策','',*limitations,'',next0,'','[逐项判定与成本](decision.json) · [分层贡献](analysis/paired_strata.csv) · [逐场记录](analysis/panel_rows.csv)']
    if s==4:
        recs=read(a/'paired_strata.csv')
        select={'both_U':'父头共同失败','affected':'分配不同','unaffected':'分配相同或无示范',
                'cross_both_fallback':'分配不同且均回退 N','cross_scored':'分配不同且均可评分'}
        text+=['','## 交互项的构成','',
            '[分配来源与回退](DESIGN_NOTES.md)列出两名学生的初始状态。AA 和 AB 在 A 上训练，BB 和 BA 在 B 上训练。先按每位学生自身的原始成功和失败划分修复与丢失。每条道路只作为一个抽样单位。','',
            '| 组别 | 场数 | 组内 AA − AB | 组内 BB − BA | 组内交互 | 对全体交互的贡献 |','|---|---:|---:|---:|---:|---:|']
        for key,title in select.items():
            subset={r['contrast']:r for r in recs if r['stratum']==key and r['order']=='mean'}
            if not subset:continue
            v=subset['interaction']
            text.append(f"| {title} | {v['n']} | {float(subset['AA_vs_AB']['score']):+.3f} | {float(subset['BB_vs_BA']['score']):+.3f} | {float(v['score']):+.3f} | {float(v['contribution']):+.3f} |")
        text+=['','共同失败与其他分组存在交叠。分配不同与其余场景构成一次全体分解，最后两行进一步分解分配不同的场景。贡献按场内差值之和除以 280。所有分组都来自训练前的菜单和父头结果。不能由组内差异识别单条示范的因果效应。']
    (root/'REPORT.md').write_text('\n'.join(text)+'\n')
    return outcome,claim+' '+next0,root/'decision.json'
