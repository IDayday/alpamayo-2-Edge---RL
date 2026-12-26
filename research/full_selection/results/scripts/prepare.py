"""Original full A assignments and learn.order partitions; immutable pre-training forwards."""
from cache import *
import numpy as np
from research.full_selection.forward import assignment,forward,cached_terms
from functools import lru_cache

if not (O/'assignments/complete.json').exists():
    nearest=js(Y/'training/nearest/design.json')['assignment']
    mapping={};public=[];menu=rows('menus')
    for arm in ('L','J','N','R1','R2','X','Y'):
        a=assignment(arm,menu,ts,book,nearest);mapping[arm]=a;write(O/'assignments'/(arm+'.json'),a)
        for m in menu:
            token=ts[m['case']];index=book['groups'][token].index(a[token])
            public.append(dict(arm=arm,case=m['case'],candidate=index,branch=m['case']+'-'+str(index),source='original nearest assignment' if arm=='N' else 'fixed menus.csv'))
    savecsv(O/'plan/assignments.csv',public);write(O/'assignments/complete.json',dict(state='ready',arms=list(mapping)))
else:mapping={a:js(O/'assignments'/(a+'.json')) for a in ('L','J','N','R1','R2','X','Y')}

if not (O/'predictions.json').exists():
    outcomes=[]
    try:
        packed=torch.load(Y/'study/main/Q192.pt',map_location='cpu',mmap=True,weights_only=True)
        proxy=torch.load(Y/'study/main/proxy.pt',map_location='cpu',mmap=True,weights_only=True)
        H=packed['H'].double().numpy();q=packed['q'].double().numpy()
        keys=packed['keys'];keep=[i for i,k in enumerate(keys) if k.startswith('retain/')]
        prior=np.eye(192,dtype=np.float64)+(.6*46/len(keep))*H[keep].sum(0)
        wanted={owner for a in mapping.values() for owner in a.values()}
        gram=cached_terms(keys,proxy['lengths'],proxy['alpha'].double().numpy(),proxy['y'].double().numpy(),H,q,wanted)
        for arm in ('L','J','N','R1','R2','X','Y'):
            try:
                owners=[mapping[arm][ts[m['case']]] for m in rows('menus')]
                outcomes.append(dict(arm=arm,state='done',**forward(owners,gram,prior)))
            except (KeyError,ValueError,np.linalg.LinAlgError) as exc:outcomes.append(dict(arm=arm,state='blocked',reason=type(exc).__name__+': '+str(exc)))
        source='original A Q192 H/q and B, proxy alpha/y mass, no re-fitted projection'
    except (FileNotFoundError,KeyError,ValueError,RuntimeError) as exc:
        outcomes=[dict(arm=arm,state='blocked',reason=type(exc).__name__+': '+str(exc)) for arm in mapping];source='original cached terms unavailable'
    write(O/'predictions.json',dict(time=time.time(),source=source,rows=outcomes))
    print('predictions_saved',flush=True)

sample_lengths=lru_cache(None)(lambda name:js(Y/'features'/(name+'.json'))['n'])
for j in rows('train'):
    d=O/'training'/j['run'];d.mkdir(exist_ok=True)
    if (d/'prepared.json').exists():continue
    c=dict(cfg,choice=j['arm'],arm=j['run'],assignment=mapping[j['arm']],seed=int(j['seed']),steps=3000,world=2,depth=5,ns=4,lr=8e-6,warm=80,cool=900,mode='tracking',preserve=1.,cap=0,parent='RC102')
    for key in ('code','parts','manifest','head'):c.pop(key,None)
    parts=learn.order(book,c['assignment'],js(Y/'study/main/tune.json'),2,3000,c['seed'])
    sizes=[]
    for rank,part in enumerate(parts):
        write(d/f'partition{rank}.json',part)
        pad=max(sample_lengths(r['name']) for r in part['rows'])
        mib=int(len(part['rows'])*5*2*8*pad*128*2/2**20)+10240
        sizes.append(dict(rank=rank,rows=len(part['rows']),padding=pad,reserve_MiB=mib))
    write(d/'design.json',c);write(d/'prepared.json',dict(run=j['run'],stage='Training',ranks=sizes,time=time.time()))
    print('prepared',j['run'],sizes,flush=True)

if not (O/'inputs/fixed.json').exists():
    entries={};cs={v:k for k,v in ts.items()}
    for arm,a in mapping.items():
        for token,owner in sorted(a.items(),key=lambda z:cs[z[0]]):
            index=book['groups'][token].index(owner);case=cs[token]
            for r,prob in learn.entries(book['samples'][owner]):
                if r['role']!='repair':continue
                key=(case,index,int(r['f']),r['role'])
                z=tune[r['owner'],r['name']]
                entries[key]=dict(meta=dict(case=case,candidate=index,branch=case+'-'+str(index),frame=int(r['f']),role=r['role'],prob=prob),sample=dict(r,alpha=z['alpha'],base=z['base']))
    for token,seq in sorted(book['keep'].items()):
        for r in seq:
            z=tune[r['owner'],r['name']];case=cs[token]
            entries[case,-1,int(r['f']),r['role']]=dict(meta=dict(case=case,candidate='',branch='K',frame=int(r['f']),role=r['role'],prob=1./len(seq)),sample=dict(r,alpha=z['alpha'],base=z['base']))
    panel=[entries[k] for k in sorted(entries)]
    write(O/'inputs/fixed.json',panel)
    write(O/'inputs/fixed_meta.json',dict(rows=len(panel),padding=max(sample_lengths(x['sample']['name']) for x in panel),indices=[0,2,5,7],source='union of seven original A assignments repair rows plus 221 original keep scenes'))
write(O/'prepared.json',dict(state='ready',time=time.time()))
