"""Materialize only the ten fixed P26 continuations, sharing rank padding per seed."""
from cache import *
from functools import lru_cache
sample_once=lru_cache(None)(sample)
length_once=lru_cache(None)(lambda key:length(sample_once(key)))
prepared=[]
for job in rows('train'):
    d=O/'train'/job['run'];d.mkdir(exist_ok=True)
    if blocked(job['run']):continue
    try:
        seq=materialize(job)
        dims=[]
        for row in seq:
            actual=sample_once(row['row'])
            row.update(sample_name=actual['name'],sample_role=actual['role'],
                source_job=actual.get('source_job',''),source_head=actual.get('source_head',''),
                supervision=actual.get('supervision','native_original'))
        for rank in (0,1):
            local=[s for s in seq if int(s['rank'])==rank]
            dims.append(max(max(int(s['old_pad']) for s in local),max(length_once(k) for k in {s['row'] for s in local})))
        prepared.append((job,seq,dims))
    except (LookupError,FileNotFoundError) as exc:
        reason=type(exc).__name__+': '+str(exc)
        write(d/'blocked.json',dict(run=job['run'],reason=reason,time=time.time()));mark(d,job,'train','blocked',0,0)
        print('blocked',job['run'],reason,flush=True)
for job,seq,dims in prepared:
    dims=[max(dd[r] for jj,ss,dd in prepared if jj['padding_group']==job['padding_group']) for r in (0,1)]
    destination=O/'schedules'/job['run'];destination.mkdir(exist_ok=True)
    if (destination/'schedule.json').exists():continue
    for row in seq:row.update(pad_length=dims[int(row['rank'])],padding_group=job['padding_group'])
    savecsv(destination/'slots.csv',seq)
    write(destination/'schedule.json',dict(run=job['run'],stage=job['stage'],padding=dims,steps=260,init_step=100,rows=len(seq),init_run=job['init_run'],template=job['template'],lr_scale=float(job['lr_scale'])))
    print('prepared',job['run'],dims,flush=True)
write(O/'prepared.json',dict(time=time.time(),ready=[j['run'] for j,ss,dd in prepared]))
