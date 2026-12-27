"""Frozen allocation to original A ranks and slot streams."""
from jobs import *
import ast,types,math,random,numpy as np
def load_sampler():
    # Execute the original CPU sampler only. Do not import the historical launcher.
    namespace={'math':math,'random':random,'np':np}
    for name,fn in [('library','entries'),('learn','order')]:
        m=ast.parse((Y/(name+'.py')).read_text())
        m.body=[t for t in m.body if isinstance(t,ast.FunctionDef) and t.name==fn]
        exec(compile(m,name,'exec'),namespace)
    return types.SimpleNamespace(entries=namespace['entries'],order=namespace['order'])
learn=load_sampler()
ts=cases()
book=js(Y/'study/main/library.json')
tune={(r['owner'],r['name']):r for r in js(Y/'study/main/tune.json')}
from functools import lru_cache
@lru_cache(None)
def size(name):return js(Y/'features'/(name+'.json'))['n']
def length(r):return size(r['name'])
def draws(part,mode,changed,rng,clock,chosen=None):
    obs=[];slots=[];index={}
    rest=sorted(chosen) if mode=='QUERIED' else [t for t in sorted(book['groups']) if t not in changed]
    nearest=chosen if mode=='QUERIED' else js(Y/'training/nearest/design.json')['assignment']
    for ids in part['batches']:
        batch=[]
        for idx in ids:
            r=part['rows'][idx];t=r['token']
            if r['role']!='retain' and (mode=='MIX' or t in changed):
                if mode=='MIX':owner=rng.choice(book['groups'][t])
                else:t=rng.choice(rest);owner=nearest[t]
                x=clock.random()
                for row,w in learn.entries(book['samples'][owner]):
                    x-=w
                    if x<=0:break
                z=tune[owner,row['name']]
                r=dict(row,token=t,alpha=z['alpha'],base=z['base'])
            k=r['owner'],r['name']
            if k not in index:index[k]=len(obs);obs.append(r)
            batch.append(index[k])
        slots.append(batch)
    return dict(rows=obs,batches=slots)
def prepare(j,recipe):
    d=O/'training'/j['head']
    with claim(d):
        if (d/'prepared.json').exists():return
        choice={ts[c]:book['groups'][ts[c]][int(i)] for c,i in recipe['assignment'].items()}
        cfg=dict(arm=j['head'],assignment=choice,seed=int(j['order']),steps=3000,world=2,depth=5,ns=4,
            lr=8e-6,warm=80,cool=900,mode='tracking',preserve=1.,cap=0,parent=j['parent'],
            job=dict(j,run=j['head'],seed=int(j['order']),save_for_eval='3000'))
        origin=tune.copy()
        if j['parent']=='B':
            for path in (O/'features_out/B').glob('*/rows/*.json'):
                x=js(path);t=ts[x['case']]
                key=t if x['candidate']=='K' else book['groups'][t][int(x['candidate'])]
                r=book['keep'][key][x['idx']] if key==t else learn.entries(book['samples'][key])[x['idx']][0]
                origin[key,r['name']]=dict(origin[key,r['name']],alpha=x['alpha'],base=x['base'])
        special=recipe.get('dynamic','fixed')
        if special=='QUERIED':
            # Exact same scene clock across the two query budgets, including failures.
            failed={ts[r['case']] for r in read(OUT/'S1/bank/panel.csv') if r['K']=='0'}
            # Preserve each uncovered scene's position, including consecutive
            # gaps. A unique empty identity keeps learn.order from collapsing
            # it into a covered scene by the common owner/name key. Every gap
            # is replaced in draws before partition materialization.
            schedule=choice.copy();samples=book['samples'].copy()
            for t in sorted(failed-set(choice)):
                gap='uncovered/'+t
                schedule[t]=gap
                samples[gap]=dict(before=[],decisions=[dict(name=gap,owner=gap,delta=0,role='repair')])
                origin[gap,gap]=dict(owner=gap,name=gap,role='repair',alpha=[],base=[])
            sample_book=dict(book,groups={t:[v] for t,v in schedule.items()},samples=samples)
            parts=learn.order(sample_book,schedule,list(origin.values()),2,3000,cfg['seed'])
            branch=random.Random(715353);clock=random.Random(int(j['order'])+715353)
            parts=[draws(part,special,failed-set(choice),branch,clock,choice) for part in parts]
        else:parts=learn.order(book,choice,list(origin.values()),2,3000,cfg['seed'])
        if special in ('MIX','AMOUNT'):
            seed=715354 if special=='MIX' else 715353
            branch=random.Random(seed);clock=random.Random(int(j['order'])+seed)
            parts=[draws(part,special,{ts[c] for c in recipe.get('changed',[])},branch,clock) for part in parts]
        sizes=[]
        for rank,part in enumerate(parts):
            write(d/f'partition{rank}.json',part)
            pad=max(length(r) for r in part['rows'])
            mib=int(len(part['rows'])*5*2*8*pad*128*2/2**20)
            sizes.append(dict(rank=rank,rows=len(part['rows']),padding=pad,kv_mib=mib,reserve_MiB=mib+11264))
        cfg['host_bank']=any(q['reserve_MiB']>78400 for q in sizes)
        if cfg['host_bank']:
            for q in sizes:q['reserve_MiB']=14000
        write(d/'design.json',cfg)
        write(d/'prepared.json',dict(run=j['head'],ranks=sizes,time=time.time(),host_bank=cfg['host_bank']))
if __name__=='__main__':
    stage,run=sys.argv[1:]
    root=OUT/stage/'frozen'
    j=next(x for x in read(root/'queue/train.csv') if x['head']==run)
    prepare(j,js(root/'recipes.json')[j['recipe']])
