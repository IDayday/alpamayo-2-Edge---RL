"""Write the evidence synthesis after the terminal scientific decision only."""
from jobs import *
import subprocess,collections

def numbers(v,p=3):
    return '、'.join(f'{x:+.{p}f}' for x in v)

def pair_table(stage,keys):
    folder=OUT/f'S{stage}/analysis'
    if not (folder/'contrasts.json').exists():return []
    contrasts=js(folder/'contrasts.json')
    records=[]
    for key in keys:
        if key not in contrasts or not contrasts[key]['distinct']:continue
        r=contrasts[key];mu=r['mean'];tx=r['transition']['mean']
        name=key.replace('_vs_',' − ').replace('BASE_random','BASE − 随机均值')
        label='L' if r['lead'] else 'D' if r['direction'] else '未过'
        records.append(f"| {name} | {numbers([o['ds'] for o in r['orders'].values()])} | {mu['ds']:+.3f} | {numbers(r['interval'])} | {numbers(r['delete_one'])} | {mu['success']:+.2f} | {mu['strict']:+.2f} | {mu['fault']:+.2f} | {tx['repair']:+.2f} | {tx['lost']:+.2f} | {label} |")
    return ['', '| 同批配对 | 各顺序 ΔDS | 平均 | 来源组区间 | 删除范围 | Δ成功 | Δ严格 | Δ责任 | Δ修复 | Δ丢失 | 门槛 |',
        '|---|---|---:|---|---|---:|---:|---:|---:|---:|---|',*records,''] if records else []

def pathways(stage,name):
    folder=OUT/f'S{stage}/analysis'
    pairs=js(folder/'contrasts.json')
    if name not in pairs or not pairs[name]['distinct']:return []
    pair=pairs[name];x=pair['transition']['mean']
    rows={r['stratum']:r for r in read(folder/'paired_strata.csv') if r['contrast']==name and r['order']=='mean'}
    label=name.replace('_vs_',' − ').replace('BASE_random','BASE − 随机均值')
    return [f"**{label}**　原失败组与原成功组分别贡献 {float(rows['U']['contribution']):+.3f}、{float(rows['K']['contribution']):+.3f} 个全场 DS 点。每个顺序平均修复数差为 {x['repair']:+.2f}，丢失数差为 {x['lost']:+.2f}，相减得到净成功差 {pair['mean']['success']:+.1f}。"+
            ('满足同时改善修复和保持的判据。' if pair['joint_advantage'] else '未满足同时改善修复和保持的判据。'),'']

def forecast(stage):
    path=OUT/f'S{stage}/analysis'
    pairs=read(path/'prediction_pairs.csv')
    items=collections.defaultdict(list)
    for r in pairs:
        if r['sign_correct']!='':items[r['estimator']].append(r)
    lines=['','| 估计器 | 可比较的非平局方向 | 整体同向 | 有方向的场内比较 | 场内同向 |','|---|---:|---:|---:|---:|']
    for key,v in items.items():
        lines.append(f"| {key} | {len(v)} | {sum(int(r['sign_correct']) for r in v)} | {sum(int(r['case_non_ties']) for r in v)} | {sum(int(r['case_hits']) for r in v)} |")
    lines+=['','同一估计器内，先把相对 N 的分差除以该场分数标准差，再对场景等权汇总。MIX 取均匀期望，回填臂单列。这里的比较共享训练头和道路，命中次数只描述一致性。场内差也包含其他替换的影响。','',
        f"[逐组预期和实测差](S{stage}/analysis/prediction_pairs.csv) · [同批选择损失](S{stage}/analysis/selection_loss.csv)。选择损失的参照为事后最高实测均分，存在乐观偏差。"]
    return lines

def skipped_reports(ledger):
    for i in range(1,7):
        n=f'S{i}';d=OUT/n
        if (d/'decision.json').exists() or ledger[n]['outcome']!='skip':continue
        cause=next((k for k in (['L6','GUIDE','S3','TEST'] if i==6 else ['L'+str(i),'S1']) if k in ledger and ledger[k]['outcome'] in ('skip','unavailable')),n)
        why=ledger[cause]['reason']
        if ledger['S1']['outcome']!='advance':why=ledger['S1']['reason']
        if i==6 and ledger['S3']['outcome'] in ('negative','inconclusive'):why='S3 没有满足全部应用资格的 W。按方案关闭生成回放和外评。'
        reason='未获得足以评价该阶段主张的干预证据。'
        if i==6:reason+='没有读取正式外域标签或用开发集代替外评。'
        note=dict(hypothesis='选择向外域迁移和等查询预算生成' if i==6 else '见协议第 '+str(i)+' 节',
            primary='W 相对 STRONG 的唯一预定检验' if i==6 else '冻结设计未释放',metrics={},conditions={'released':False},
            claim=reason,limitations=why,outcome='skip',next='FINAL' if i==6 else '按固定依赖继续',
            cost='未进行该阶段正式训练或终点评测',evidence=['../ledger.json'],technical='按科学前置条件跳过')
        write(d/'decision.json',note)
        (d/'REPORT.md').write_text('\n\n'.join([f'# {n}　{note["hypothesis"]}',why,reason,note['cost'],'[上游判据与执行记录](../ledger.json)'])+'\n')

def history_links(ledger):
    logs=subprocess.check_output(['git','log','--format=%H %s','--','research/student_value/results/ledger.json'],cwd=R,text=True)
    commits={}
    for row in logs.splitlines():
        ref,_,what=row.partition(' Student Value · ')
        label=what.split(' ')[0]
        if label in ledger:commits[label]=ref
    info=['','## 冻结、实测与判读的提交','']
    for key,r in ledger.items():
        ref=commits.get(key)
        label=f"[{key}](https://github.com/IDayday/alpamayo-2-Edge---RL/commit/{ref})" if ref else key
        info.append(f"- {label}　{r['outcome']}　{r['reason']}")
    return info

def finish():
    ledger=js(OUT/'ledger.json')
    skipped_reports(ledger)
    evidence={n:js(OUT/n/'decision.json') for n in ledger if n[0]=='S' and n[1:].isdigit()}
    budget=read(OUT/'budget.csv')
    total=lambda k:sum(int(r[k]) for r in budget)
    new=total('new_heads');steps=total('committed_updates')
    cal=sum(int(r['episodes']) for r in budget if r['node'] in ('PROBE','STUDENTS'))
    dev=sum(int(r['episodes']) for r in budget if r['node'] in ('E2','E3','E4','E5'))
    external=sum(int(r['episodes']) for r in budget if r['node']=='TEST')
    time_cost=js(OUT/'device_time.json')['hours']['all']
    s1,s2,s3,s4,s5,s6=[evidence[f'S{i}'] for i in range(1,7)]
    lines=['# 成功示范的教学价值能否在训练前预测','',
        '## 研究结论','',
        '同一起点可以有多条让教师成功的路径。这里检验在相同学生、场景抽样、训练成本和保留池下，更换一组完整示范是否改变学生最终的自主驾驶表现。干预单位是训练分配，终点为独立重置的原生闭环。','']
    if (OUT/'S2/analysis/contrasts.json').exists():
        p=js(OUT/'S2/analysis/contrasts.json')
        if p['BASE_AMOUNT']['lead'] and p['N_AMOUNT']['lead'] and s2['outcome']!='advance':
            lines+=['**最清楚的结果是训练机会有价值。** 保留预定置换组的监督，FM 和最近示范两种分配均稳定领先把同一预算回填到其余场景的方案。进一步把最近示范换成 FM 首选，没有得到同样强度的证据。需要分开回答“要不要教这些场景”和“这些场景该教哪条示范”。','']
    if s3.get('eligible_for_test') is False:
        lines+=['**没有估计器取得正式应用资格。** 因此本轮没有进行价值引导的教师查询回放、应用训练或外域测试。没有结果支持以新算法全面取代简单规则。','']
    for i,d in enumerate([s1,s2,s3,s4,s5,s6],1):
        lines.extend([f"**[S{i}](S{i}/REPORT.md)　{d['outcome']}**　"+d['claim']+(' '+d['limitations'] if d['outcome'] in ('skip','unavailable') else ''),''])
    lines+=['## 从成功示范到可检验的选择','',
        'RC102 的 280 场首评有 221 场原成功、59 场原失败，采用严格条件则为 218 与 62。原失败中 46 场有 562 条教师候选。13 场没有合格示范的原失败保留在全部主比较内。主开发库按 43 条来源记录分五折，估分时排除目标折的校准反馈和参考几何。无法消除父头与既往研究见过这些道路的事实。','',
        f"父头 A 的 64 个校准场景各用三个动作随机偏移。其中 {s1['informative']} 场、{s1['informative_drives']} 条来源记录满足回报有差且行为梯度非零。主基线为 {s1['BASE'] or '不可用'}，简单参照为 {s1['SIMPLE'] or '不可用'}，额外参照为 {s1['REF'] or '不可用'}。",'',
        '| 估计器 | 可评分场 | 两半一致率 | 实际替换 | 来源组 | 基线门槛 |','|---|---:|---:|---:|---:|---|']
    for m,v in s1['metrics'].items():
        st='不可得' if v['agreement'] is None else f"{v['agreement']:.1%}"
        lines.append(f"| {m} | {v['scorable']} | {st} | {v['replaced']} | {v['drives']} | {'通过' if v['base_eligible'] else '未过'} |")
    lines+=['','[校准回合](S1/calibration/episodes.csv) · [逐分支分数](S1/estimation/scores.csv) · [选取重合](S1/estimation/overlap.csv) · [估计成本](S1/estimation/cost.csv)','',
        'PAD 使用记录车辆的独立参考与 NavSafe 回报，属于任务适配。CUPID 理论似然不可得，速度场平方范数属于代理。FM 做场内选择，区别于原工作的异常项过滤。行为投影是对真实可训练参数梯度的近似。分数只表示方向和排序，无法给单条示范标注有校准误差界的 DS 增益。','',
        'PAD 与 CUPID_P 均未进入独立训练臂，当前研究无法判定它们的原始算法与 FM 谁更有效。各方法的覆盖范围及分半方式也不同。FM 在同一候选菜单上划分噪声，PAD 和 CUPID_P 划分的是校准道路与参考梯度。详见[原始方法与本轮适配的差别](S1/ADAPTATION.md)。','',
        '## 整组替换是否值得','',
        'BASE 与 SIMPLE 在本轮指向同一份 FM 分配。N 为每场最近示范，MIX 在每次修复槽内均匀抽取同场分支，AMOUNT 将置换组的修复机会回填到其他场景。一次物理训练使用两个同步进程完成 3,000 次全局更新。每个顺序和分配组合共享同一评测批次内的场景。别名重复的比较不再单列。','',
        '差值均为左臂减右臂。L 要求两个顺序分别为正、均值至少 1.0、按来源组重采样 20,000 次的 95% 区间下界和逐组删除后的最小值均为正，同时严格成功不减、责任接触不增。D 保留两顺序方向和安全条件。区间衡量道路构成的敏感性，不能涵盖训练随机性。']
    diag=OUT/'S1/stability_detail/summary.json'
    if diag.exists():
        result=js(diag)
        idx=lines.index('## 整组替换是否值得')
        for method in ('PAD','CUPID_P'):
            z=result[method]
            lines[idx:idx]=[f"**{method} 的补充描述**　分半反馈方向的余弦中位数为 {z['feedback_cos']['median']:.3f}，经各自二阶矩调整后为 {z['adjusted_cos']['median']:.3f}。同场候选两两次序的平均一致率为 {z['mean_within_menu_agreement']:.1%}。",'']
            idx+=2
        lines[idx:idx]=['以上补充分析只读冻结分数和投影，不能区分参考几何、回报定义与校准样本的各自作用，也不进入研究判据。','']
    if (OUT/'S2/analysis/means.json').exists():
        lines+=pair_table(2,['BASE_random','BASE_vs_RAND1','BASE_vs_RAND2','BASE_vs_N','BASE_vs_AMOUNT','N_vs_AMOUNT','BASE_vs_MIX','BASE_vs_REF'])
        lines+=pathways(2,'BASE_random')+pathways(2,'BASE_vs_N')+pathways(2,'BASE_vs_AMOUNT')+pathways(2,'N_vs_AMOUNT')
        lines+=[s2['claim'],'','匹配随机限制在同场相近干预时刻、长度及初始距离的候选中。回填比较修复机会给这一组还是其他场景。MIX 每次在同场抽完整分支，用来检验多解监督。三种对照回答不同问题。','']
    if (OUT/'S3/analysis/means.json').exists():
        lines+=['### S2 的事前预测与实测次序']
        lines+=forecast(2)
        lines+=['','## 方法增量与外评资格','',s3['claim']]
        lines+=pair_table(3,['BASE_vs_N','BASE_vs_MIX','CENTER_vs_PAD_P','CENTER_vs_N','GUARD_vs_CENTER','CENTER_vs_SIMPLE','CENTER_vs_BASE','CENTER_vs_REF','CENTER_vs_MIX','GUARD_vs_BASE','GUARD_vs_N','GUARD_vs_MIX'])
        for k in ('BASE_vs_N','BASE_vs_MIX','CENTER_vs_PAD_P','CENTER_vs_N','GUARD_vs_CENTER','GUARD_vs_N'):lines+=pathways(3,k)
        lines+=[s3['next'],'','| 进入检查的分配 | 未通过的必要条件 |','|---|---|']
        for n,result in s3['application'].items():
            lines.append(f"| {n} | "+('、'.join(k for k,x in result['gates'].items() if not x) or '全部满足')+' |')
        lines+=['','CENTER 用同场回报波动减少道路难度混杂，PAD_P 在同样的梯度和几何上做全局中心化。GUARD 只约束预测的局部响应。稳定的分配与正向的配对效果需要独立判断。即使通过开发门，仍不能据此声称超过论文原方法或具备未见道路的迁移优势。']
        lines+=['','### S3 的事前预测与实测次序']
        lines+=forecast(3)
        lines+=['','GUARD 沿用 CENTER 的原始评分，在已确定的场景上额外做保留几何筛选。上表按原分计，不能将两行当作独立的排序证据。低于 50% 分半门槛的方法仅作探索性记录。']
    if (OUT/'S3/analysis/repeated_head_orders.csv').exists():
        rows=read(OUT/'S3/analysis/repeated_head_orders.csv')
        changed=sum(int(x['changed_success']) for x in rows);joined=sum(int(x['n']) for x in rows)
        lines+=['',f"六个同权重端点在 S2 和 S3 两批形成 {joined:,} 个对应回合，其中 {changed} 个成功状态变化。仅把复用头换回旧批记录会改变 MIX 与 N 的排序。两个批次提供对评测波动的观察，不能作为新的训练顺序计数。详见[同权重比较](S3/analysis/repeated_head_orders.csv)和[替换敏感性](S3/analysis/substitution.csv)。"]
    lines+=['','## 学生特异性与学不会的可能机制','',
        'A 为 RC102，B 为历史 joint。两者用同一教学菜单和保留输入，各自重算父动作、去噪输入和反馈。历史 joint 见过该库，交叉只涉及同架构的两个能力阶段。','']
    if (OUT/'S4/crossover.csv').exists():
        r=read(OUT/'S4/crossover.csv');diff=[v for v in r if v['different']=='True']
        lines+=[f"冻结规则在两位学生间改变 {len(diff)} 场选择，覆盖 {len(set(v['drive'] for v in diff))} 条来源记录。交互项为两名学生各自方案相对对方方案之差的平均。"]
    if (OUT/'S4/estimation/assignment_sources.csv').exists():
        parts=collections.Counter(r['source'] for r in read(OUT/'S4/estimation/assignment_sources.csv') if r['different']=='True')
        lines+=['',f"其中 {parts['both_fallback']} 场来自两端都缺少完整 FM 标签而分别回退到自己的最近示范，{parts['scored']} 场来自两个可打分菜单的置换差异。干预针对含回退的完整规则，不能把全部差异归因于 FM 排序。见[分配来源](S4/DESIGN_NOTES.md)。"]
    lines+=pair_table(4,['AA_vs_AB','BB_vs_BA','interaction','AA_vs_NA','BB_vs_NB'])
    lines+=[s4['claim'],'']
    if (OUT/'S5/factors/selection.json').exists():
        fact=js(OUT/'S5/factors/selection.json')
        if 'tag' in fact:
            factor={'information':'预测控制时对同步特权输入的依赖','consistency':'与其他道路相近决策的动作偏差'}.get(fact['tag'],fact['tag'])
            lines+=[f"在相同场景、相同介入时刻及相近教师 DS、修复长度与初始距离下，选取 {len(fact['pairs'])} 对示范检验{factor}。用奇数决策配对，偶数决策同向比例 {fact['even_agreement']:.1%}，平均方向差 {fact['even_gap']:+.5g}。",'']
    lines+=pair_table(5,['GOOD_vs_BAD'])
    lines+=[s5['claim'],'','成功描述教师在其输入和控制条件下能完成场景。学生还需要从部署输入恢复决策，并在自主驾驶中把学到的动作转化为进度和安全。机制测量只能支持已配对的特定干预，不能分离所有共同变化，也不能从一次失败反推出唯一原因。','',
        '## 生成、迁移与独立确认','',f"训练侧生成回放　{ledger['GUIDE']['reason']}",'',s6['claim'],'']
    if (OUT/'S6/analysis/paired.json').exists():
        for name,t in js(OUT/'S6/analysis/paired.json').items():
            lines+=[f"{name} 的执行 EPDMS 差落在 {t['lower']['mean']:+.5f} 至 {t['upper']['mean']:+.5f} 的缺失窗口界内。",'']
    lines+=['没有满足来源隔离的新鲜同域确认集。历史 WorldEngine 面板最多提供外域复核。未做域间指标换算，也未换测试域再试。','',
        '## 论文可以支持的主张与后续问题','',
        '本研究把成功教师的选择、修复机会的分配、旧能力保持、估计器误差和学生身份分开检验。固定采样预算与终点，用成组反事实直接连接训练前排序和训练后的闭环表现。可主张的范围限于各阶段通过的预定检验。多个方法共用同一开发库，筛查所得的最好均值不能代替独立确认。','',
        '后续值得解决的问题包括如何取得由训练来源完全隔离的新鲜道路，如何用更多独立训练顺序分离训练方差，以及怎样设计可单独操纵信息可见性且不改变教师动作的干预。本轮未追加这些实验。','',
        '## 预算、复用与恢复','',
        f"共完成 {new} 个新训练头，{steps:,} 次提交更新。两个校准节点共 {cal} 回合，开发面板新增 {dev:,} 回合，外域 {external:,} 回合。逐设备合并并发时段后为 {time_cost:.2f} GPU 小时，包含启动和技术恢复。负载按派发与十分钟巡检的离散快照记录，无法据此证明连续利用率。",'',
        '复用原 A 示范和保留池、RC102 及历史 joint、冻结编码与 KV、原生控制器和评测接口。新学生各自初始化优化器。相同训练输入和顺序只训练一次。校准梯度故障从私有历史恢复，已评分回合不重试。','',
        '[学生与预算](TRAINING.md) · [预算](budget.csv) · [任务用量](resources.csv) · [设备时数](device_time.json) · [技术恢复](S1/recovery.md) · [台账](ledger.json) · [接续入口](progress.md)','']
    supplement=OUT/'external/trace300/design.json'
    if supplement.exists():
        b=js(supplement)
        pos=lines.index('## 论文可以支持的主张与后续问题')
        lines[pos:pos]=[f"S3 判定后收到的 [TRACE300 研发面板](external/trace300/README.md)已按来源排除 D 和原外评道路，选出 {b['selected_drives']} 条记录的 {b['selected_edits']} 场。其中 {b['selected_sjc_training_edits']} 场曾用于 SJC55/110 训练。本研究没有在该面板上运行模型或读取终点。它没有替换 S1 冻结的历史 WorldEngine 104 场。",'']
    for i in range(2,7):
        root=OUT/f'S{i}'
        paths=['frozen/design.json','frozen/aliases.csv','training/checkpoints.csv','native/episodes.csv','analysis/contrasts.json','analysis/paired_strata.csv','analysis/paired.json','decision.json']
        lines.append(f"- S{i}　"+' · '.join(f'[{p}](S{i}/{p})' for p in paths if (root/p).exists()))
    lines+=history_links(ledger)
    path=OUT/'FINAL.md';path.write_text('\n'.join(lines)+'\n')
    return 'done','已按冻结条件结题，报告含支持、未决、受限主张和实际消耗。',path
