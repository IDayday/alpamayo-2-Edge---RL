"""Prepare fixed P23 continuations and the shared P24 prefix/full future draw."""
from cache import *
from functools import lru_cache

sample_once=lru_cache(None)(sample)
length_once=lru_cache(None)(lambda key:length(sample_once(key)))
prepared=[]
for job in rows('train'):
    d=O/'train'/job['run'];d.mkdir(exist_ok=True)
    if alias(job['run']) or blocked(job['run']):continue
    selection=None
    if job['stage']=='P24':
        gatepath=O/'capture'/job['padding_group']/'gate.json'
        if not gatepath.exists():continue
        if not (O/'train'/job['init_run']/'snapshot_100.json').exists():continue
    if job['capture_id']:
        if job['stage']=='P23':
            if job['rule']=='first':
                if not (O/'sources'/job['capture_id']/'source.json').exists():continue
            else:
                selection=js(OLD2122/'capture'/job['capture_id']/'gate.json')['selection']
                if job['rule']=='live_pre' and not (O/'sources'/job['capture_id']/'source.json').exists():continue
        else:
            gate=js(O/'capture'/job['capture_id']/'gate.json')
            if gate['status']=='blocked':continue
            selection=gate.get('selection')
    try:
        seq=materialize(job,book,ts,learn.entries,rows('retain'),selection)
        required=seq
        if job['stage']=='P24start':
            required=materialize(dict(job,init_step=0,steps=260,rule='fresh'),book,ts,learn.entries,rows('retain'))
        dims=[]
        for row in seq:
            actual=sample_once(row['row'])
            row.update(sample_name=actual['name'],sample_role=actual['role'],
                       source_job=actual.get('source_job',''),source_head=actual.get('source_head',''),
                       supervision=actual.get('supervision','native_original'))
        for rank in (0,1):
            local=[s for s in required if int(s['rank'])==rank]
            dims.append(max(max(int(s['old_pad']) for s in local),max(length_once(k) for k in {s['row'] for s in local})))
        prepared.append((job,seq,dims))
    except (LookupError,FileNotFoundError) as exc:
        reason=type(exc).__name__+': '+str(exc)
        write(d/'blocked.json',dict(run=job['run'],reason=reason,time=time.time()))
        mark(d,job,'train','blocked',0,0)
        print('blocked',job['run'],reason,flush=True)
for job,seq,dims in prepared:
    dims=[max(dd[r] for jj,ss,dd in prepared if jj['padding_group']==job['padding_group']) for r in (0,1)]
    destination=O/'schedules'/job['run'];destination.mkdir(exist_ok=True)
    if (destination/'schedule.json').exists():continue
    for row in seq:row.update(pad_length=dims[int(row['rank'])],padding_group=job['padding_group'])
    savecsv(destination/'slots.csv',seq)
    write(destination/'schedule.json',dict(run=job['run'],stage=job['stage'],padding=dims,
              steps=int(job['steps']),init_step=int(job['init_step']),rows=len(seq),init_run=job['init_run'],template=job['template'],lr_scale=float(job['lr_scale'])))
    print('prepared',job['run'],dims,flush=True)
write(O/'prepared.json',dict(time=time.time(),ready=[j['run'] for j,ss,dd in prepared]))
