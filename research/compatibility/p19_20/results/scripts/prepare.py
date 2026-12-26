"""Materialize the committed schedules and their required per-rank cache padding."""
from cache import *
from functools import lru_cache

sample_once=lru_cache(None)(sample)
length_once=lru_cache(None)(lambda key:length(sample_once(key)))
prepared=[];targets=[]
for job in rows('train'):
    d=O/'train'/job['run'];d.mkdir(exist_ok=True)
    try:
        chosen=target(job,book,ts)
        if job['arm'] in ('EA','EB'):
            origin=14 if job['arm']=='EA' else 12
            program=book['groups'][ts['c152']][origin].split('-',2)[2]
            targets.append(dict(run=job['run'],arm=job['arm'],branch=chosen,entry=38,original_entry=63,original_candidate=origin,program=program))
        seq=materialize(job,book,ts,learn.entries,rows('retain'))
        for s in seq:
            r=sample_once(s['row']);s.update(sample_name=r['name'],sample_role=r['role'])
        dims=[]
        for rank in (0,1):
            local=[s for s in seq if int(s['rank'])==rank]
            if job['rule']=='cross':dims.append(max(int(s['pad_length']) for s in local))
            else:dims.append(max(length_once(k) for k in {s['row'] for s in local}))
        prepared.append((job,seq,dims))
    except (LookupError,FileNotFoundError) as e:
        reason=type(e).__name__+': '+str(e)
        write(d/'blocked.json',dict(run=job['run'],reason=reason,time=time.time()))
        mark(d,job,'train','blocked',0,0)
        print('blocked',job['run'],reason,flush=True)
for job,seq,dims in prepared:
    if job['rule']!='cross':
        dims=[max(dd[r] for jj,ss,dd in prepared if jj['padding_group']==job['padding_group']) for r in (0,1)]
    for s in seq:s.update(pad_length=dims[int(s['rank'])],padding_group=job['padding_group'])
    directory=O/'schedules'/job['run'];directory.mkdir(exist_ok=True)
    savecsv(directory/'slots.csv',seq)
    write(directory/'schedule.json',dict(run=job['run'],stage=job['stage'],padding=dims,steps=int(job['steps']),rows=len(seq),target=target(job,book,ts)))
    print('prepared',job['run'],dims,flush=True)
savecsv(O/'targets.csv',targets)
write(O/'prepared.json',dict(time=time.time(),ready=[j['run'] for j,ss,dd in prepared]))
