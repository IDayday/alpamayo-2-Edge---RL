"""Prepare only fixed continuation rows, without reading autonomous evaluation data."""
from cache import *
from functools import lru_cache

sample_once=lru_cache(None)(sample)
length_once=lru_cache(None)(lambda key:length(sample_once(key)))
prepared=[]
for job in rows('train'):
    d=O/'train'/job['run'];d.mkdir(exist_ok=True)
    if alias(job['run']) or blocked(job['run']):continue
    selection=None
    if job['capture_id']:
        path=O/'capture'/job['capture_id']/'gate.json'
        if not path.exists():continue
        gate=js(path)
        if gate['status']=='blocked':continue
        selection=gate.get('selection')
    try:
        probs=None
        if job['rule'] in ('quota','flat'):
            branch='c152-12' if job['group']=='D2' else 'c080-8'
            probs={f"{branch}@{r['f']}":float(p) for r,p in learn.entries(branch_data(branch,book,ts)) if r['role']=='repair'}
        seq=materialize(job,probs=probs,selection=selection)
        dims=[]
        for row in seq:
            actual=sample_once(row['row'])
            row.update(sample_name=actual['name'],sample_role=actual['role'],
                       source_job=actual.get('source_job',''),source_head=actual.get('source_head',''),
                       supervision=actual.get('supervision','native_original'))
        for rank in (0,1):
            local=[s for s in seq if s['rank']==rank]
            dims.append(max(max(s['old_pad'] for s in local),max(length_once(k) for k in {s['row'] for s in local})))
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
    for row in seq:row.update(pad_length=dims[row['rank']],padding_group=job['padding_group'])
    savecsv(destination/'slots.csv',seq)
    write(destination/'schedule.json',dict(run=job['run'],stage=job['stage'],padding=dims,
              steps=260,init_step=100,rows=len(seq),init_run=job['init_run'],template=job['template'],
              selection=js(O/'capture'/job['capture_id']/'gate.json').get('selection') if job['capture_id'] else None))
    print('prepared',job['run'],dims,flush=True)
write(O/'prepared.json',dict(time=time.time(),ready=[j['run'] for j,ss,dd in prepared]))
