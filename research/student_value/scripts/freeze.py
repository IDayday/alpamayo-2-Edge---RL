"""Blind stage plans, deduplicated by complete sampling and optimization inputs."""
from jobs import *
import subprocess as sp,collections
import queue_plan
from dispatch import putjob,add_native
def recipe(parent,assignment,mode='fixed',changed=None):
    return dict(parent=parent,assignment=assignment,dynamic=mode,changed=sorted(changed or []))
def prior(stage):
    recipes={}
    for i in range(2,min(stage,6)):
        f=OUT/f'S{i}/frozen'
        if not (f/'recipes.json').exists():continue
        configs=js(f/'recipes.json')
        for r in read(f/'arms.csv'):
            if r['source']=='train':recipes[f"S{i}/{r['arm']}"]=configs[r['recipe']]
    return recipes
def freeze(stage,logical,labels,decisions,comparisons,panel=None):
    d=OUT/f'S{stage}/frozen';d.mkdir(exist_ok=True,parents=True)
    old=prior(stage) if stage<6 else {}
    aliases=[];arms=[];unique={};calls={}
    for name,r in logical.items():
        owner=next((n for n,t in unique.items() if r==t),None)
        if owner is None:
            owner=name;unique[name]=r
            source=next((n for n,t in old.items() if r==t),'train')
            arms.append(dict(arm=name,parent=r['parent'],recipe=name,source=source))
        aliases.append(dict(logical=name,physical=owner,reason='same complete recipe and order' if owner!=name else 'physical'))
        calls[name]=owner
    savecsv(d/'arms.csv',arms);savecsv(d/'aliases.csv',aliases)
    write(d/'recipes.json',unique)
    write(d/'design.json',dict(stage=stage,labels=labels,conditions=decisions,contrasts=comparisons,
         train=js(OUT/'S1/engine.json')['train'],sampling='original A rank/scene/time schedule. MIX and AMOUNT use separate branch and clock streams.',
         seeds=dict(orders=queue_plan.FRESH if stage==6 else queue_plan.DEV,AMOUNT=715353,MIX=715354,time='order + branch seed for dynamic arms',
         eval=0,action_offset=0),baseline='First native A root, or the corresponding original B parent',
         invalid='Incomplete comparisons remain unresolved. Only unscored runtime interruptions can be resumed.',
         endpoint='final 3000; no checkpoint selection',gate='PROTOCOL.md §'+str(stage),frozen_utc=time.strftime('%FT%TZ',time.gmtime())))
    if panel is None:panel=read(OUT/'S1/bank/panel.csv')
    savecsv(d/'panel.csv',[dict(case=r['case'],drive=r['drive']) for r in panel])
    savecsv(d/'assignments.csv',[dict(arm=n,parent=a['parent'],case=c,candidate=i,
        dynamic=a['dynamic'],replacement_pool='all except affected' if c in a['changed'] else '')
        for n,a in logical.items() for c,i in sorted(a['assignment'].items())])
    if stage in (2,3):
        from forecast import materialize
        materialize(d,logical)
    if not (d/'queue').exists():
        tmp=O/'materialized'/f'S{stage}'
        # queue_plan owns creation, and completion is published atomically.
        tmp.parent.mkdir(exist_ok=True)
        if tmp.exists():tmp.rename(tmp.with_name(tmp.name+'_interrupted_'+str(time.time_ns())))
        sp.run([sys.executable,str(SV/'queue_plan.py'),str(stage),str(d/'arms.csv'),str(d/'panel.csv'),str(tmp)],check=True)
        tmp.rename(d/'queue')
    return d
def score(h='A'):
    return js(OUT/('S1' if h=='A' else 'S4')/'estimation/estimators.json')
def s2():
    z=score();b=z['BASE'];N=z['N'];assign=z['assign'];base=assign[b]
    changed=sorted(c for c in N if N[c]!=base[c])
    arms={'N':recipe('A',N),'BASE':recipe('A',base)}
    for name,r in z['random'].items():arms[name]=recipe('A',r)
    arms.update(AMOUNT=recipe('A',N,'AMOUNT',changed),MIX=recipe('A',N,'MIX'))
    for role in ('SIMPLE','REF'):
        if z[role]:arms[role]=recipe('A',assign[z[role]])
    return freeze(2,arms,{n:z[n] if n in ('BASE','SIMPLE','REF') else n for n in arms if n!='N'}|{'N':'nearest'},
        dict(affected=changed,prediction='BASE higher DS than the matched random mean and N. Expected strict non-decrease and no extra fault contacts. AMOUNT tests opportunity cost independently.',
             primary='L(BASE,RAND mean) and positive average vs both draws and L(BASE,N)',
             indistinguishable_random=any(a==b0 for a,b0 in [(base,z['random']['RAND1']),(base,z['random']['RAND2']),(z['random']['RAND1'],z['random']['RAND2'])])),
        dict(BASE_random=dict(BASE=1,RAND1=-.5,RAND2=-.5),BASE_N=dict(BASE=1,N=-1),
             BASE_AMOUNT=dict(BASE=1,AMOUNT=-1),N_AMOUNT=dict(N=1,AMOUNT=-1)))
def s3():
    z=score()
    arms={};labels={}
    for m in ['N','MIX','BASE','SIMPLE','REF','PAD_P','CENTER','GUARD']:
        key=z[m] if m in ('BASE','SIMPLE','REF') else m
        if not key:continue
        if m in ('PAD_P','CENTER','GUARD'):
            if not z['stats'][m]['stable']:continue
            if m in ('CENTER','GUARD') and not z['center_signal']:continue
            # Stability is defined per estimator. GUARD filters the already frozen
            # CENTER menu. It needs no trained CENTER checkpoint to produce its own
            # assignment. Without that control it cannot earn preservation credit.
        labels[m]=key;arms[m]=recipe('A',z['N'] if m=='MIX' else z['assign'][key],'MIX' if m=='MIX' else 'fixed')
    return freeze(3,arms,labels,dict(prediction='CENTER exceeds PAD_P and N in DS without sacrificing strict successes or safety. GUARD avoids K losses without reducing U repairs.',
        main='L(CENTER,PAD_P) and L(CENTER,N)',guard='both orders no extra losses and no fewer repairs, >=3 fewer losses, D(GUARD,CENTER)',
        eligibility={m:dict(agreement=z['stats'][m]['agreement'],meets_half_threshold=z['stats'][m]['stable'],
            signal_available=(m=='PAD_P' or z['center_signal']),included=m in arms) for m in ('PAD_P','CENTER','GUARD')},
        missing_comparison='No preservation claim or GUARD test eligibility without a distinct, stable CENTER endpoint. No centering claim without both CENTER and PAD_P.',
        application='first eligible unique arm per protocol, no searching',order=['GUARD','CENTER','PAD_P','BASE','REF','SIMPLE']),
        dict(CENTER_PAD_P=dict(CENTER=1,PAD_P=-1),CENTER_N=dict(CENTER=1,N=-1),GUARD_CENTER=dict(GUARD=1,CENTER=-1)))
def execution(n):
    stage='S'+n[1:];d=OUT/stage/'frozen'
    node=O/'queue'/n
    if (node/'released').exists():return
    import prepare
    q=d/'queue';recipes=js(d/'recipes.json')
    for j in read(q/'train.csv'):
        prepare.prepare(j,recipes[j['recipe']])
        run=j['head'];z=js(O/'training'/run/'prepared.json')
        needs=[v['reserve_MiB'] for v in z['ranks']]
        ram=sum(v['kv_mib'] for v in z['ranks'])+25000 if z['host_bank'] else 16000
        putjob(n,'fit_'+run,'train',[run],needs,ram=ram,priority=-1)
    if n!='E6' and (n!='E3' or read(q/'train.csv')):
        heads={h['head']:h for h in read(q/'heads.csv')};drives={r['case']:r['drive'] for r in read(d/'panel.csv')}
        tasks=[]
        for r in read(q/'episodes.csv'):
            head=heads[r['head']];source=head['source']
            if source!='train':
                src,arm=source.split('/');r['head']=f"{src}_{r['order']}_{arm}"
            tasks.append(dict(r,drive=drives[r['case']],parent=head['parent'],mode='autonomous',stage=n,step=3000))
        add_native(n,tasks)
    node.mkdir(parents=True,exist_ok=True);(node/'released').touch()
