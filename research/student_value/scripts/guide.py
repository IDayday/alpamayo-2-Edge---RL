"""Bounded historical teacher replay with a separate, irreversible proposal publication."""
from jobs import *
import numpy as np,random,collections,sys
from scores import Score,available,vec,pairpick
D=OUT/'S6/guide'
S1=OUT/'S1'
def menus():
    ts=cases()
    panel={r['case']:r for r in read(S1/'split/development.csv')}
    order={}
    for row in read(S1/'bank/panel.csv'):
        if row['K']=='1':continue
        c=row['case'];t=ts[c]
        f0=js(Y/'bank/root/orig'/t/'row.json')['points']
        seq={}
        for j,f in enumerate(f0):
            path=Y/f'bank/root/grid/{t}/{f}'
            for program in js(path/'source.json')['schedules']:
                seq[j,program]=(path,f)
        order[c]=seq
    return ts,panel,order
def outcome(t,seq,item):
    path,f=seq[item];prog=item[1]
    z=js(path/'result.json')
    if z['state']!='complete' or prog not in z['records']:raise Missing('计划中的历史尝试缺少完整终止记录。')
    r=z['records'][prog]
    return bool(r['ok']),f'{t}-{f}-{prog}',f
class Missing(Exception):pass
def method():return js(OUT/'S3/decision.json')['W_method']
def proposals():
    ts,panel,order=menus()
    picks={};evidence=[];m=method();fallback_count={}
    # All training statistics use a nested split. No held-out drive can enter
    # either the scored menus or the estimation of the scorer itself.
    book=js(Y/'study/main/library.json')
    for hold in sorted({panel[c]['drive'] for c in order}):
        scored=Score('A',exclude=hold)
        for fold in range(5):
            scored.inputs(fold,0)
        rolls=collections.defaultdict(list);unscorable=set()
        for c,menu in order.items():
            if panel[c]['drive']==hold:continue
            for item in menu:
                ok,k,_=outcome(ts[c],menu,item)
                if not ok:rolls[item].append(0.);continue
                if k not in book['aliases']:raise Missing('合格历史分支没有原去重映射。')
                idx=book['groups'][ts[c]].index(book['aliases'][k])
                val=scored.pred[0,c].get(m)
                if not available(val):
                    # The fixed S1 menu fallback is N. Use distances only in
                    # training drives, never in the held-out proposal menu.
                    if m!='FM':raise Missing('排除推荐折后无法建立完整的训练侧优先级。')
                    val=scored.pred[0,c]['N'];unscorable.add(c)
                v=np.asarray(val)
                if m=='GUARD':
                    offset=np.asarray(scored.offsets[0,c])
                    v=np.where(offset<=offset[scored.N[c]],v,-np.inf)
                # Average percentile for ties, on the deduplicated qualified menu.
                pct=(np.sum(v<v[idx])+.5*(np.sum(v==v[idx])+1))/len(v)
                rolls[item].append(float(pct))
        fallback_count[hold]=len(unscorable)
        for c,menu in order.items():
            if panel[c]['drive']!=hold:continue
            priority={k:float(np.mean(rolls[k])) if rolls[k] else 0. for k in menu}
            seq=sorted(menu,key=lambda k:(-priority[k],*k))
            picks[c]=seq[:4]
            for rank,item in enumerate(seq):
                evidence.append(dict(case=c,held_drive=hold,entry=item[0],program=item[1],rank=rank+1,
                    observations=len(rolls[item]),priority=priority[item]))
    rng=random.Random(715356);plan=[]
    for c,seq in sorted(order.items()):
        for arm,selected in [('GUIDE',picks[c]),('UNIFORM',rng.sample(sorted(seq),min(4,len(seq))))]:
            for i,(j,p) in enumerate(selected):
                plan.append(dict(case=c,drive=panel[c]['drive'],arm=arm,position=i+1,entry=j,program=p))
    savecsv(D/'priority.csv',evidence);savecsv(D/'locked.csv',plan)
    write(D/'freeze.json',dict(method=m,training_menus_with_N_fallback=fallback_count,
        fallback='S1 N if FM is undefined on a menu. Revealed choices use only retrieved branches.',
        rule='nested OOF calibration; training priority excludes target drive, calibration also excludes scoring fold; original relative entry order then program ID',uniform=715356))
def rank(menu,m,scorer,fold):
    keys=sorted(menu);base=min(keys,key=lambda i:(menu[i]['distance'],i))
    if m=='SHORT':v=[-menu[i]['actions'] for i in keys]
    elif m=='CTRL':v=[-menu[i]['ctrl'] for i in keys]
    elif m=='FM':v=[-np.mean(menu[i]['fm']) if menu[i]['fm'] else None for i in keys]
    else:
        tag='CENTER' if m=='GUARD' else m
        direction=next((x['x'] for x in scorer.directions if x['method']==tag),None)
        if direction is None:raise Missing('缺少隔离后的回合反馈。')
        g='cupid' if m=='CUPID_P' else 'gradient'
        v=[float(np.asarray(menu[i][g])@direction) if menu[i][g] is not None else None for i in keys]
        if m=='GUARD':
            if fold not in scorer.geoms:raise Missing('保留矩阵不可识别。')
            G,g0,W=scorer.geoms[fold]
            V=np.linalg.solve(G,(g0+(.625/46)*(np.asarray([menu[i][g] for i in keys])-vec(menu[base],g))).T)
            cost=np.sum(V*(W@V),axis=0)
            v=[x if cost[j]<=cost[keys.index(base)] else -np.inf for j,x in enumerate(v)]
    if any(x is None for x in v):return base,base
    return keys[pairpick(v,keys.index(base))],base
def reveal():
    ts,panel,order=menus();book=js(Y/'study/main/library.json')
    disclosed=[];menus0=collections.defaultdict(dict)
    for j in read(D/'locked.csv'):
        c=j['case'];t=ts[c]
        ok,k,f=outcome(t,order[c],(int(j['entry']),j['program']))
        bag=menus0[j['arm'],c];idx=None;duplicate=False
        if ok:
            if k not in book['aliases']:raise Missing('缺少去重映射。')
            idx=book['groups'][t].index(book['aliases'][k]);duplicate=idx in bag
            if not duplicate:bag[idx]=js(O/'features_out/A'/c/f'{idx}.json')
        disclosed.append(dict(j,start=f,qualified=ok,candidate=idx,duplicate=duplicate))
    savecsv(D/'revealed.csv',disclosed)
    selected=collections.defaultdict(dict);dec=[]
    for f in range(5):
        rule=Score('A',exclude=f);rule.inputs(f,0)
        for (arm,c),menu in sorted(menus0.items()):
            if int(panel[c]['fold'])!=f:continue
            best=base=None
            if menu:
                best,base=rank(menu,method(),rule,f)
                selected[arm][c]=best
            dec.append(dict(case=c,arm=arm,menu=len(menu),candidate=best,nearest_unlocked=base))
    savecsv(D/'selected.csv',dec)
    cost={a:dict(attempts=sum(x['arm']==a for x in disclosed),distinct=sum(len(v) for (arm,c),v in menus0.items() if arm==a),
            covered=len(selected[a]),unsolved_fraction=1-len(selected[a])/len(order)) for a in ('GUIDE','UNIFORM')}
    if not all(selected.values()):raise Missing('至少一臂没有可用于等预算回填的分支。')
    write(D/'result.json',dict(selected=selected,cost=cost,method=method(),source='bounded historical replay'))
def execute():
    D.mkdir(parents=True,exist_ok=True)
    try:
        if not (D/'freeze.json').exists():proposals()
        done=O/'guide_published'
        if not done.exists():
            from flow_run import publish
            (O/'pending_push').write_text('GUIDE proposals')
            publish('GUIDE proposals before disclosure')
            done.touch()
        if not (D/'result.json').exists():reveal()
    except Missing as exc:
        write(D/'unavailable.json',dict(reason=str(exc),no_training=True))
        return 'unavailable',str(exc),D/'unavailable.json'
    return 'done','两份清单先行公开，随后按原历史记录定额回放。',D/'result.json'
