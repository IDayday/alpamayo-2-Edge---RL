"""Dual-parent crossover and ordered, held-out mechanism test."""
from jobs import *
from dispatch import putjob,pending
from freeze import score,recipe,freeze
import itertools,collections,math,numpy as np
S1=OUT/'S1'
def decline(n,reason,metrics):
    i=4 if n=='L4' else 5
    d=OUT/f'S{i}';d.mkdir(parents=True,exist_ok=True)
    x=dict(hypothesis='分配的学生特异性' if i==4 else '示范可学性机制干预',
        primary='完整交叉矩阵及各自 N 对照' if i==4 else 'GOOD 对 BAD 的稳定领先及两顺序修复数',
        metrics=metrics,conditions=dict(eligible=False),claim='该假设未决。',limitations=reason,
        outcome='unavailable',next='依赖节点按协议跳过，保留 S3 资格。',cost='无新增训练或正式评测',
        evidence='decision.json',technical=reason)
    write(d/'decision.json',x)
    (d/'REPORT.md').write_text(f"# S{i}　{x['hypothesis']}\n\n{reason}\n\n{x['claim']}本阶段没有启动训练或正式评测。保留 S3 结论。\n")
    return 'unavailable',reason,d/'decision.json'
def cross():
    m=js(OUT/'S3/decision.json')['diagnostic_method']
    a,b=score('A'),score('B')
    sa,sb=a['assign'][m],b['assign'][m]
    change=sorted(c for c in sa if sa[c]!=sb[c]);drives={r['case']:r['drive'] for r in read(S1/'bank/panel.csv')}
    nd=len({drives[c] for c in change})
    both={'method':m,'affected':change,'drives':nd,'stability_A':a['stats'][m]['agreement'],'stability_B':b['stats'][m]['agreement'],
        'B_exposure':'historical joint, 3000 A-bank updates; no architecture change'}
    savecsv(OUT/'S4/crossover.csv',[dict(case=c,drive=drives[c],A=sa[c],B=sb[c],NA=a['N'][c],NB=b['N'][c],different=c in change) for c in sorted(sa)])
    if len(change)<6 or nd<4 or not (a['stats'][m]['stable'] and b['stats'][m]['stable']):
        return decline('L4',f"{m} 产生 {len(change)} 个不同选择，覆盖 {nd} 条来源记录。最低要求为 6 场、4 条记录且两端稳定。实际分半一致率为 {both['stability_A']} 和 {both['stability_B']}。",both)
    arms={'AA':recipe('A',sa),'AB':recipe('A',sb),'BB':recipe('B',sb),'BA':recipe('B',sa),
          'NA':recipe('A',a['N']),'NB':recipe('B',b['N'])}
    d=freeze(4,arms,dict(AA=m,AB=m,BA=m,BB=m,NA='N_A',NB='N_B'),
        dict(both,prediction='Both AA−AB and BB−BA are positive for both orders. I passes L. Neither own allocation loses to its nearest rule in mean DS, strict or fault.'),
        dict(interaction={'AA':.5,'AB':-.5,'BA':-.5,'BB':.5}))
    return 'done','已冻结两名学生及同一菜单的完整双向交叉。',d/'design.json'
def ridge(X,Y,mask,train,test):
    mean=X[train].mean(0);sd=X[train].std(0)
    T=(X-mean)/np.where(sd>1.e-10,sd,1)
    # Each coordinate uses exactly the available labels. Intercept is unpenalized.
    out=np.zeros_like(Y[test])
    validsets=collections.defaultdict(list)
    for i in range(10):validsets[tuple(mask[train,i])].append(i)
    for flag,cols in validsets.items():
        idx=train[np.asarray(flag,bool)]
        A=T[idx];B=Y[idx][:,cols];mu=B.mean(0);a=A.mean(0)
        A=A-a
        W=np.linalg.solve(A.T@A+len(A)*.01*np.eye(A.shape[1]),A.T@(B-mu))
        out[:,cols]=(T[test]-a)@W+mu
    return (((out-Y[test])**2)*mask[test]).sum(1)/mask[test].sum(1)
def information(data):
    R,X,Z,y,mask,fold,drives,parity=data
    if any(len(row)==0 for row in Z):return None
    if len({len(r) for r in Z})!=1:return None
    Z=np.asarray(Z)
    # Matched design width. Masked columns are zero in the deployment-only arm.
    P=np.column_stack([X,Z]);A=np.column_stack([X,np.zeros_like(Z)])
    loss=np.zeros((len(y),2))
    for h in (1,0):
        for k in range(5):
            train=np.where((fold!=k)&(parity==h))[0]
            test=np.where((fold==k)&(parity==h))[0]
            for j,xb in enumerate([A,P]):loss[test,j]=ridge(xb,y,mask,train,test)
    savecsv(OUT/'S5/factors/information.csv',[dict(case=r['case'],candidate=r['candidate'],index=r['index'],
        deploy=loss[i,0],with_privilege=loss[i,1],gap=loss[i,0]-loss[i,1]) for i,r in enumerate(R)])
    return loss[:,0]-loss[:,1]
def consistency(data):
    R,X,Z,y,mask,fold,drives,parity=data
    speed=np.array([r['speed'] for r in R]);nav=np.array([r['nav'] for r in R])
    X=X/np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1.e-12)
    gaps=np.full(len(R),np.nan);details=[]
    for start in range(0,len(R),256):
        distances=1-X[start:start+256]@X.T
        for i,d in enumerate(distances,start):
            valid=(parity==parity[i]) & (drives!=drives[i]) & (nav==nav[i]) & (np.abs(speed-speed[i])<=2.)
            choices={};idx=np.where(valid)[0]
            for j in idx[np.argsort(d[idx],kind='stable')]:
                choices.setdefault(R[j]['case'],j)
                if len(choices)==8:break
            if len(choices)!=8:continue
            ids=list(choices.values())
            available=mask[i]&mask[ids].all(0)
            if not available.any():continue
            gaps[i]=np.abs(y[i,available]-np.median(y[ids][:,available],axis=0)).mean()
            details.append(dict(case=R[i]['case'],candidate=R[i]['candidate'],index=R[i]['index'],gap=gaps[i],
                             neighbors=' '.join(f"{R[j]['case']}-{R[j]['candidate']}@{R[j]['index']}" for j in ids)))
    savecsv(OUT/'S5/factors/consistency.csv',details)
    return gaps
def match(data,values,tag):
    d=OUT/'S5/factors';z=score()
    rows,_,_,_,_,_,drv,parity=data
    by=collections.defaultdict(list)
    for i,r in enumerate(rows):by[r['case'],r['candidate']].append(i)
    meta=collections.defaultdict(dict)
    menu={(r['case'],int(r['candidate'])):float(r['d']) for r in read(S1/'estimation/scores.csv')}
    agg=[]
    for (c,j),ids in by.items():
        r=rows[ids[0]]
        v=dict(case=c,candidate=j,drive=str(drv[ids[0]]),ds=r['ds'],start=r['start'],length=r['length'],d=menu[c,j])
        for h,label in [(1,'odd'),(0,'even')]:
            idx=[k for k in ids if parity[k]==h]
            v[label]=float(np.average(values[idx],weights=[rows[k]['prob'] for k in idx])) if idx and np.isfinite(values[idx]).all() else None
        meta[c][j]=v;agg.append(v)
    savecsv(d/(tag+'_branch.csv'),agg)
    matches=[]
    for c,b in meta.items():
        avail=[v for v in b.values() if v['odd'] is not None and v['even'] is not None]
        if len(avail)<2:continue
        sd=float(np.std([r['odd'] for r in avail]));distance_std=float(np.std([r['d'] for r in b.values()]))
        if sd==0:continue
        possible=[]
        for x,y in itertools.combinations(avail,2):
            if x['start']!=y['start'] or abs(x['ds']-y['ds'])>1 or abs(x['length']-y['length'])>2:continue
            if abs(x['d']-y['d'])>.5*distance_std:continue
            low,high=sorted((x,y),key=lambda v:v['odd'])
            magnitude=(high['odd']-low['odd'])/sd
            if magnitude<.5:continue
            possible.append(dict(case=c,drive=x['drive'],good=low['candidate'],bad=high['candidate'],
                standardized=magnitude,odd_gap=high['odd']-low['odd'],even_gap=high['even']-low['even'],start=x['start'],
                teacher_gap=abs(x['ds']-y['ds']),length_gap=abs(x['length']-y['length']),distance_gap=abs(x['d']-y['d']),
                distance_sd=distance_std,odd_sd=sd))
        if possible:matches.append(min(possible,key=lambda v:(-v['standardized'],v['good'],v['bad'])))
    keep=[];counts=collections.Counter()
    for r in sorted(matches,key=lambda v:(-v['standardized'],v['case'],v['good'],v['bad'])):
        if counts[r['drive']]>=2:continue
        keep.append(r);counts[r['drive']]+=1
        if len(keep)==12:break
    savecsv(d/(tag+'_pairs.csv'),keep)
    return keep,len(counts)
def factors():
    d=OUT/'S5/factors';d.mkdir(parents=True,exist_ok=True)
    q=O/'queue/FACTORS'
    menu=sorted(score()['N'])
    if not (q/'released').exists():
        for i in range(0,len(menu),3):
            putjob('FACTORS',f'factor_{i:03d}','factors',menu[i:i+3],[1],priority=0,ram=6500)
        (q/'released').touch()
        return
    _,done,_=pending()
    if any(p.stem not in done for p in q.glob('*.json')):return
    split={r['case']:r for r in read(S1/'split/development.csv')}
    x=[];z=[];y=[];rows=[]
    for c in menu:
        directory=O/'mechanism'/c
        rec=js(directory/'rows.json');arrays=np.load(directory/'inputs.npz')
        rows.extend(rec);x.extend(arrays['X']);z.extend(arrays['Z']);y.extend(arrays['y'])
    data=(rows,np.array(x,dtype=np.float64),z,np.asarray(y)/np.tile([.085,.15],5),
        np.repeat(np.asarray([r['valid'] for r in rows],bool),2,axis=1),
        np.array([int(split[r['case']]['fold']) for r in rows]),np.array([split[r['case']]['drive'] for r in rows]),
        np.array([r['index']%2 for r in rows]))
    info={'features':'Edge frozen token and velocity feature means, initial estimated speed, navigation. Privileged columns use pre-action steering, exact speed and contemporaneous static lane geometry, never actor futures.',
          'split':'Original drive folds. Fit, match and score odd and even independently. Even effect does not select the pair.',
          'actions':'five steer/longitudinal pairs divided by 0.085/0.15. Ridge mean residual squared + 0.01 weight norm squared, unpenalized intercept.',
          'attempts':[]}
    for tag,fn in [('information',information),('consistency',consistency)]:
        v=fn(data)
        if v is None:
            info['attempts'].append(dict(tag=tag,reason='missing synchronized features'));continue
        keep,nd=match(data,v,tag)
        info['attempts'].append(dict(tag=tag,pairs=len(keep),drives=nd))
        if len(keep)>=6 and nd>=4:
            gap=[r['even_gap'] for r in keep]
            info.update(tag=tag,pairs=keep,even_agreement=float(np.mean(np.array(gap)>0)),even_gap=float(np.mean(gap)))
            write(d/'selection.json',info)
            return 'done',f"按优先级确定 {tag}，共 {len(keep)} 个配对。",d/'selection.json'
    info['attempts'].append(dict(tag='execution tolerance',reason='no bank-wide paired disturbance protocol in existing A data'))
    write(d/'selection.json',info)
    return decline('FACTORS','现有机制量不能构成至少 6 场、4 条记录的匹配干预。没有全库同协议扰动记录。',info)
def lock5():
    d=OUT/'S5';settings=js(d/'factors/selection.json')
    rows=settings['pairs'];z=score()
    s3=js(OUT/'S3/decision.json');rule=s3['diagnostic_method']
    scores={(r['case'],int(r['candidate'])):r for r in read(S1/'estimation/scores.csv')}
    arms={m:z['N'].copy() for m in ('GOOD','BAD')};hits=[]
    for r in rows:
        c=r['case'];good=r['good'];bad=r['bad']
        arms['GOOD'][c]=good;arms['BAD'][c]=bad
        def value(i):
            v=scores[c,i]
            if not v.get(rule):return None
            if rule=='GUARD' and float(v['guard_offset_0'])>float(scores[c,z['N'][c]]['guard_offset_0']):return -np.inf
            return float(v[rule])
        x,y=value(good),value(bad)
        if x is not None and y is not None:hits.append(int(x>y));r['rule_hit']=hits[-1]
        r.update(rule=rule,rule_good=str(x),rule_bad=str(y))
    frozen=d/'frozen';savecsv(frozen/'rankings.csv',rows)
    info=dict(tag=settings['tag'],manipulation=settings['even_agreement']>=2/3 and settings['even_gap']>0,
        agreement=settings['even_agreement'],heldout_delta=settings['even_gap'],W_all=len(hits)==len(rows),
        W_agreement=float(np.mean(hits)) if hits else None,rule=rule,application_eligible=s3['eligible_for_test'],
        affected=sorted(r['case'] for r in rows),prediction='lower odd mechanism score improves DS without fewer repairs; reserve even rows for manipulation')
    write(frozen/'manipulation.json',info)
    if not info['manipulation']:return decline('L5',f"{settings['tag']} 偶数决策同向比例 {info['agreement']:.1%}，平均差 {info['heldout_delta']:.5g}。未同时达到 2/3 及均差为正，不换机制。",info)
    d=freeze(5,{k:recipe('A',r) for k,r in arms.items()},dict(GOOD='low',BAD='high'),info,dict(GOOD_BAD={'GOOD':1,'BAD':-1}))
    return 'done','已冻结单一机制及独立操纵检验，允许执行配对训练。',d/'design.json'
def step(n):return {'FACTORS':factors,'L4':cross,'L5':lock5}[n]()
