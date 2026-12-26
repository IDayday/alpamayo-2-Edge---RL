"""Materialize only saved C assignments and the original C learn.order slots."""
from cache import *
from functools import lru_cache
sample_lengths=lru_cache(None)(lambda name:js(Y/'features'/(name+'.json'))['n'])
public=[]
for head in rows('heads'):
    try:
        c=js(Y/'training'/head['template']/'design.json')
        selected=c.get('assignment')
        if selected is None:selected=js(Y/'study/main/choices'/(c['choice']+'.json'))['assignment']
        write(O/'assignments'/(head['arm']+'.json'),selected)
        for row in read(R/'research/results/assignments.csv'):
            if row['bank']=='C' and row['arm']==head['arm']:public.append({k:row[k] for k in ('case','arm','candidate')})
        if head['source']!='O':continue
        d=O/'training'/head['run'];d.mkdir(exist_ok=True)
        if (d/'prepared.json').exists():continue
        c=dict(c,arm=head['run'],assignment=selected,seed=int(head['seed']),parent='j_protected')
        for key in ('code','parts','manifest','head','calibration','census','cameras'):c.pop(key,None)
        parts=learn.order(book,selected,js(Y/'study/main/tune.json'),2,3000,c['seed']);sizes=[]
        for rank,part in enumerate(parts):
            write(d/f'partition{rank}.json',part)
            pad=max(sample_lengths(r['name']) for r in part['rows'])
            mib=int(len(part['rows'])*5*2*8*pad*128*2/2**20)+10240
            sizes.append(dict(rank=rank,rows=len(part['rows']),padding=pad,reserve_MiB=mib))
        write(d/'design.json',c);write(d/'prepared.json',dict(run=head['run'],stage='Training',ranks=sizes,time=time.time()))
        print('prepared',head['run'],sizes,flush=True)
    except (OSError,KeyError,ValueError) as exc:
        reason=type(exc).__name__+': '+str(exc)
        write(O/'heads'/head['head']/'blocked.json',dict(reason=reason))
        if head['source']=='O':write(O/'training'/head['run']/'blocked.json',dict(reason=reason))
savecsv(O/'plan/assignments.csv',public)
# Parent and reused endpoint are read directly, never replaced or retrained.
for name in ('root','C41_B'):
    try:
        with checkpoint(name).open('rb'):pass
    except OSError as exc:
        reason=type(exc).__name__+': '+str(exc)
        targets=rows('train') if name=='root' else [spec(name)]
        for h in targets:
            dest=O/'training'/h['run'] if name=='root' else O/'heads'/h['head']
            write(dest/'blocked.json',dict(reason=reason))
write(O/'prepared.json',dict(state='ready',time=time.time()))
