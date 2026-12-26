"""Fixed draws, shared padding and unique same-history second-path inputs."""
from cache import *
from functools import lru_cache
sample_once=lru_cache(None)(sample)
length_once=lru_cache(None)(lambda key:length(sample_once(key)))
prepared=[];inputs={r['branch']:{} for r in rows('panel')}
(O/'cache_inputs').mkdir(exist_ok=True)
for job in rows('train'):
    d=O/'train'/job['run'];d.mkdir(exist_ok=True)
    if blocked(job['run']):continue
    try:
        seq=materialize(job,book,ts,learn.entries,rows('retain'))
        future=materialize(dict(job,init_step=0,steps=260),book,ts,learn.entries,rows('retain'))
        dims=[];required={}
        for row in seq:
            actual=sample_once(row['row'])
            row.update(sample_name=actual['name'],sample_role=actual['role'],source_job='',source_head='root',supervision='native_original')
            if int(row['pair']):
                branch=row['row'].split('@')[0]
                item=dict(row=row['row'],name=actual['name'],frame=int(actual['f']),n=length_once(row['row']),parent='RC102',owner=actual['owner'],train_required=True,first_probe=False)
                required[actual['name']]=item;inputs[branch][actual['name']]=item
        for rank in (0,1):
            dims.append(max(length_once(key) for key in {s['row'] for s in future if int(s['rank'])==rank}))
        prepared.append((job,seq,dims,list(required.values())))
    except (LookupError,FileNotFoundError) as exc:
        write(d/'blocked.json',dict(run=job['run'],reason=type(exc).__name__+': '+str(exc)));mark(d,job,'train','blocked',0,0)
for branch,items in inputs.items():
    first=next(r for r,_ in learn.entries(branch_data(branch,book,ts)) if r['role']=='repair')
    key=branch+'@'+str(first['f']);actual=sample_once(key)
    item=items.setdefault(actual['name'],dict(row=key,name=actual['name'],frame=int(actual['f']),n=length_once(key),parent='RC102',owner=actual['owner'],train_required=False))
    item['first_probe']=True
    write(O/'cache_inputs'/(branch+'.json'),list(items.values()))
for job,seq,dims,required in prepared:
    dims=[max(dd[r] for jj,ss,dd,rr in prepared if jj['padding_group']==job['padding_group']) for r in (0,1)]
    destination=O/'schedules'/job['run'];destination.mkdir(exist_ok=True)
    if (destination/'schedule.json').exists():continue
    for row in seq:row.update(pad_length=dims[int(row['rank'])],padding_group=job['padding_group'])
    savecsv(destination/'slots.csv',seq);write(destination/'requires.json',required)
    write(destination/'schedule.json',dict(run=job['run'],stage=job['stage'],padding=dims,steps=int(job['steps']),init_step=int(job['init_step']),rows=len(seq),init_run=job['init_run'],template=job['template'],lr_scale=float(job['lr_scale'])))
    print('prepared',job['run'],dims,flush=True)
write(O/'prepared.json',dict(time=time.time(),ready=[j['run'] for j,ss,dd,rr in prepared]))
