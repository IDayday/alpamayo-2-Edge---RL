"""Conditional transfer and final state. Historical external results cannot count as fresh."""
from jobs import *
import numpy as np,collections,math
from freeze import freeze,recipe,score
from dispatch import pending,putjob
from archive import chunks
D=OUT/'S6'
def lock6():
    ref=OUT/'S3';winner=js(ref/'decision.json')['W']
    observed=js(ref/'analysis/means.json');labels=js(ref/'frozen/design.json')['labels']
    alias={r['logical']:r['physical'] for r in read(ref/'frozen/aliases.csv')}
    recipes=js(ref/'frozen/recipes.json')
    pool=[m for m in ('N','SIMPLE','MIX') if m in alias and alias[m]!=alias[winner] and labels[m]!=labels[winner]]
    if not pool:
        path=D/'frozen/unavailable.json'
        write(path,dict(reason='no different simple control',W=winner))
        return 'unavailable','无可区分的简单外评参照。',path
    strongest=max(pool,key=lambda m:observed[m]['score'])
    rules={'W':winner,'STRONG':strongest}
    other=next((m for m in ['BASE','REF'] if m in alias and alias[m] not in (alias[winner],alias[strongest])
        and labels[m] in ['PAD','CUPID']),None)
    if other:rules['RESEARCH']=other
    arms={k:recipes[alias[v]] for k,v in rules.items()}
    names={k:labels[v] for k,v in rules.items()}
    if js(OUT/'ledger.json')['GUIDE']['outcome']=='done':
        for arm,choices in js(D/'guide/result.json')['selected'].items():
            arms[arm]=recipe('A',choices,'QUERIED');names[arm]=arm
    panel=read(OUT/'S1/split/external.csv')
    f=freeze(6,arms,names,dict(source=rules,external=True,domain='WorldEngine',prediction='Higher executed EPDMS for W than STRONG; GUIDE minus UNIFORM is secondary only.',
        research_comparator=other,endpoint='native 20 decisions, 5 executed 0.1-second increments; 13 rolling EPDMS windows',
        seeds='Use frozen external roster seed * 100 + decision 4..23 for all endpoints. Override generic NavSafe defaults.',
        missing='each missing window contributes [0,1] with denominator 13 throughout',
        parent='one paired A reference per scene, no invented K/U',claim='historical external evidence only'),
        dict(W_STRONG=dict(W=1,STRONG=-1)),panel)
    roster={r['case']:r for r in panel}
    heads={r['head']:r for r in read(f/'queue/heads.csv')}
    rows0=[]
    for j in read(f/'queue/episodes.csv'):
        r=roster[j['case']];h=heads[j['head']]
        rows0.append(dict(j,drive=r['drive'],eval_seed=r['seed'],mode='external',stage='TEST',parent=h['parent'],step=3000))
    for r in panel:
        rows0.append(dict(case=r['case'],drive=r['drive'],eval_seed=r['seed'],mode='external',stage='TEST',
            parent='A',arm='parent',step=0,head='A',job='reference_'+r['case'],block='S6_1222253_'+r['case'],
            position=0,order='reference',action_offset=0))
    savecsv(f/'external.csv',rows0)
    return 'done',f"封存 WorldEngine 的 W 与 STRONG，分别为 {names['W']} 和 {names['STRONG']}。历史外评只作旁证。",f/'design.json'
def test():
    f=D/'frozen';q=O/'queue/TEST'
    if not (q/'released').exists():
        groups=collections.defaultdict(list)
        for j in read(f/'external.csv'):groups[j['block']].append(j)
        for block,group in groups.items():
            putjob('TEST',block,'external',['TEST',block],[21700],tasks=sorted(group,key=lambda r:int(r['position'])),
                requires=sorted({r['head'] for r in group}))
        (q/'released').touch();return
    _,done,_=pending()
    if any(p.stem not in done for p in q.glob('*.json')):return
    records=[];windows=[];plans=[]
    for r in read(f/'external.csv'):
        root=O/'native'/r['job'];roll=js(root/'rollout.json')
        result=js(root/'private_score.json')
        seq=roll['trajectory'];v=result['executed']
        records.append(dict(r,seconds=roll['seconds'],steps=len(seq),complete=int(len(seq)==20 and roll['invalid'] is None),
            invalid=int(roll['invalid'] is not None),collision=int(any(k['collision'] for k in seq)),
            windows=v['windows'],observed_epdms=v['mean'],lower=result['lower'],upper=result['upper'],status='done',fallback=0))
        for idx,x in enumerate(v['rows']):windows.append(dict(job=r['job'],index=idx,**{k:y for k,y in x.items() if k!='stamp_us'}))
        for x in seq:plans.append(dict(job=r['job'],**{k:y for k,y in x.items() if k in ('i','seed','tokens','plan','error','lateral','along','yaw_error','collision')}))
    savecsv(D/'native/windows.csv',windows);savecsv(D/'native/episodes.csv',records)
    chunks(D/'native','plans',plans)
    return 'done','全部端点同批完成一次性外评并揭盲。',D/'native/episodes.csv'
def bounds(series,ids):
    drives=sorted(set(ids));groups=[drives.index(i) for i in ids]
    sums=np.bincount(groups,weights=series);size=np.bincount(groups)
    rng=np.random.default_rng(241223);p=rng.integers(0,len(drives),size=(20000,len(drives)))
    boot=sums[p].sum(1)/size[p].sum(1);delete=(sums.sum()-sums)/(size.sum()-size)
    return dict(mean=float(np.mean(series)),interval=np.quantile(boot,[.025,.975]).tolist(),delete_one=[float(delete.min()),float(delete.max())])
def s6():
    rows=read(D/'native/episodes.csv');orders=['1222253','1222254','1222255']
    panel=read(D/'frozen/panel.csv');ids=[r['drive'] for r in panel]
    data={(r['arm'],r['order'],r['case']):r for r in rows}
    aliases={r['logical']:r['physical'] for r in read(D/'frozen/aliases.csv')}
    def values(arm,k,field):
        return np.array([float(data[aliases.get(arm,arm),k,r['case']][field]) for r in panel])
    summary=[]
    for arm in [*aliases,'parent']:
        for order in orders if arm!='parent' else ['reference']:
            summary.append(dict(arm=arm,order=order,lower=values(arm,order,'lower').mean(),upper=values(arm,order,'upper').mean(),
                missing_windows=int(13*len(panel)-values(arm,order,'windows').sum()),completion=int(values(arm,order,'complete').sum()),
                contacts=int(values(arm,order,'collision').sum())))
    savecsv(D/'analysis/panel_rows.csv',rows)
    savecsv(D/'analysis/scores.csv',summary)
    result={}
    for a,b in [('W','STRONG'),('W','RESEARCH'),('GUIDE','UNIFORM')]:
        if a not in aliases or b not in aliases:continue
        contrast={}
        for u,v in [('lower','upper'),('upper','lower')]:
            ar=np.array([values(a,k,u)-values(b,k,v) for k in orders])
            contrast[u]=dict(orders=ar.mean(1).tolist(),**bounds(ar.mean(0),ids))
        result[a+'_'+b]=contrast
    write(D/'analysis/paired.json',result)
    primary=result['W_STRONG']
    outcome='negative' if all(z<0 for z in primary['upper']['orders']) else 'inconclusive'
    msg='该外域面板曾用于历史研究，不能判为全新独立确认。'
    write(D/'decision.json',dict(hypothesis='价值规则相对最强简单基线具有迁移优势。',primary='W−STRONG',metrics=result,
        conditions=dict(fresh=False,can_confirm=False),claim=msg,limitations='WorldEngine 原生 13 窗口 EPDMS 单域报告，未与 DS 混合。',
        outcome=outcome,next='FINAL',cost='budget.csv',evidence=['analysis/scores.csv','analysis/paired.json','native/windows.csv'],
        technical='未观测窗口按 [0,1] 逐个处理，不删除回合。'))
    text=['# S6　历史外域复核','',msg,'','| 臂 | 顺序 | EPDMS 下界 | 上界 | 缺失窗口 | 完整回合 | 接触 |','|---|---:|---:|---:|---:|---:|---:|']
    for t in summary:
        text.append(f"| {t['arm']} | {t['order']} | {t['lower']:.5f} | {t['upper']:.5f} | {t['missing_windows']} | {t['completion']} | {t['contacts']} |")
    for key,v in result.items():
        text+=['',f"{key} 平均差的缺失界为 {v['lower']['mean']:+.5f} 至 {v['upper']['mean']:+.5f}。边界分别按来源组重采样，区间为 {v['lower']['interval']} 和 {v['upper']['interval']}。"]
    text+=['','各场等权。每个场景 20 次决策，每次执行 5 个 0.1 秒步长。每场固定 13 个重叠窗口，缺失项取 0 与 1 分别计算。完成指渲染及原生策略完成全程，接触按原生几何记录。没有引入 NavSafe 成功或责任定义。']
    (D/'REPORT.md').write_text('\n'.join(text)+'\n')
    return outcome,msg,D/'decision.json'
def step(n):
    if n=='GUIDE':
        import guide
        return guide.execute()
    if n=='L6':return lock6()
    if n=='TEST':return test()
    if n=='S6':return s6()
    if n=='FINAL':
        from finalize import finish
        return finish()
    raise KeyError(n)
