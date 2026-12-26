"""Export executed raw records; no outcome comparison or research analysis."""
from jobs import *
from archive import Jsonl
from contextlib import ExitStack
import gzip,shutil,re,math

dest=Path(os.environ['OUT']);statuses=[];actors={}
case_names=tuple(cases().items())

def sanitize(text):
    for key in sorted(('OLD1718','OLD1516','OLD1314','OLD1012','OLD789','OLD456','OLD','CODE','O','Y','H15','H','R','P'),key=lambda k:-len(os.environ[k])):
        text=text.replace(os.environ[key],'$'+key)
    for c,t in case_names:text=text.replace(t,c)
    text=re.sub(r'/(?:mnt|root|tmp|home|app)/[^\s"\x27\]\)]+','<runtime>',text)
    return re.sub(r'\b[0-9a-f]{16}\b',lambda m:m.group() if m.group().isdigit() else actors.setdefault(m.group(),'actor'+str(len(actors)+1).zfill(5)),text)

def clean(value):
    if isinstance(value,float) and not math.isfinite(value):return None
    if isinstance(value,str):return sanitize(value)
    if isinstance(value,dict):
        if 'actors' in value and 'ego_polygon' in value:
            def relevant(actor):
                p=actor.get('relative_position',[])
                distance=actor.get('polygon_distance')
                return (distance is not None and distance<=50) or (len(p)>=2 and p[0]*p[0]+p[1]*p[1]<=2500)
            value=dict(value,actors=[a for a in value['actors'] if relevant(a)],actor_window_m=50)
        return {k:actors.setdefault(str(v),'actor'+str(len(actors)+1).zfill(5)) if k in ('id','agent_id') and v not in (None,'') else clean(v) for k,v in value.items()}
    if isinstance(value,list):return [clean(v) for v in value]
    return value

def json_stream(path):
    if path.exists():yield from lines(path)

def closed(stage):
    out=dest/stage;out.mkdir(exist_ok=True);episodes=[];dispatch=[]
    with ExitStack() as stack:
        streams={k:stack.enter_context(Jsonl(out,k)) for k in ('queries','ticks','events','errors')}
        for j in rows('episodes'):
            if j['stage']!=stage:continue
            directory=O/'native'/j['job'];result=js(directory/'result.json');episodes.append(result)
            statuses.append(dict(js(directory/'status.json'),case=j['case'],rep=j['rep'],block=j['block'],position=j['position']))
            for attempt,p in enumerate(sorted(x for x in directory.iterdir() if x.is_dir()),1):
                if (p/'dispatch.json').exists():
                    row=js(p/'dispatch.json');row['worker']=next((a for a in ('worker-1','worker-6','worker-7','35e0') if a in row['worker']),'authorized')
                    dispatch.append(dict(row,attempt=attempt))
                for name in ('queries','ticks','events'):
                    for r in json_stream(p/(name+'.jsonl')):streams[name].write(clean(dict(job=j['job'],attempt=attempt,**r)))
                metrics=p/'results/navsafe_metrics.json'
                if metrics.exists():
                    r=js(metrics)
                    streams['events'].write(clean(dict(job=j['job'],attempt=attempt,event='termination',
                       status=r['status'],metrics=r.get('metrics'),breakdown=r.get('driving_score_breakdown'),
                       termination=r.get('termination',{}))))
                if result.get('rc',0) or result['status'] in ('error','fallback'):
                    for name in ('wrapper.log','eval.log'):
                        if (p/name).exists():
                            text=sanitize((p/name).read_text(errors='replace'))
                            for i in range(0,len(text),65536):streams['errors'].write(dict(job=j['job'],attempt=attempt,log=name,part=i//65536,text=text[i:i+65536]))
    savecsv(out/'episodes.csv',episodes);savecsv(out/'dispatch.csv',dispatch)


def measurements(stage):
    out=dest/stage;slots=[];snapshots=[]
    with Jsonl(out,'steps') as log:
        for job in rows('train'):
            if job['stage']!=stage:continue
            d=O/'train'/job['run']
            statuses.append(js(d/'status.json'))
            if blocked(job['run']):continue
            slots.extend(clean(read(d/'slots.csv')))
            for path in sorted(d.glob('steps_rank*.jsonl')):
                for r in lines(path):log.write(clean(dict(r,attempt_file=path.name)))
            for step in (100,260):
                if step<=int(job['steps']):
                    snapshots.append(dict(js(d/f'snapshot_{step}.json'),init='RC102',
                       weights=f"train/{job['run']}/{step}.pt",
                       rank_states=' '.join(f"train/{job['run']}/state_{step}_rank{rank}.pt" for rank in (0,1)),
                       continuity='same master and optimizer from k=1'))
    if slots:
        with gzip.open(out/'slots.csv.gz','wt',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in slots for k in r)),lineterminator='\n')
            w.writeheader();w.writerows(slots)
    if snapshots:savecsv(out/'checkpoints.csv',snapshots)
    for step in (100,260):
        dense_jobs=[(i,j) for i,j in enumerate(rows('dense')) if j['stage']==stage and int(j['step'])==step]
        with Jsonl(out,f'dense_k{step}') as log:
            for i,j in dense_jobs:
                d=O/'dense/rows'/str(i);statuses.append(dict(js(d/'status.json'),task=i,step=step))
                if blocked(j['head']):continue
                for phase in range(10):
                    for r in lines(d/f'{phase}.jsonl'):log.write(clean(dict(task=i,run=spec(j['head'])['run'],**r)))
        names={j['head'] for j in rows('fm4') if j['stage']==stage and int(j['step'])==step and not blocked(j['head'])}
        if not names:continue
        with Jsonl(out,f'fm4_k{step}') as log:
            for row in rows('keep'):
                d=O/'fm4'/stage/str(step)/row['row'];statuses.append(dict(js(d/'status.json'),step=step))
                for r in js(d/'samples.json'):
                    if r['head'] in names:log.write(clean(dict(r,stage=stage)))
    referenced={j['head'] for j in rows('episodes') if j['stage']==stage}
    savecsv(out/'heads.csv',[dict(spec(head),evaluation_stage=stage) for head in sorted(referenced)])


def main():
    shutil.copytree(O/'plan',dest/'plan',dirs_exist_ok=True)
    shutil.copyfile(O/'targets.csv',dest/'plan/targets.csv')
    write(dest/'plan/pressure_release.json',js(O/'pressure_release.json'))
    blocked_runs=[js(p) for p in (O/'train').glob('*/blocked.json')]
    if blocked_runs:savecsv(dest/'plan/blocked.csv',clean(blocked_runs))
    for stage in ('P19a','P19b','P20a','P20b','P20c'):closed(stage);measurements(stage)
    savecsv(dest/'status.csv',statuses)
    commands=[]
    for line in (O/'commands').read_text().splitlines():
        worker,tag,devices,mode,*args=line.split()
        commands.append(dict(worker=worker,tag=tag,devices=devices,mode=mode,args=' '.join(args),rc=int((O/'logs'/(tag+'.rc')).read_text())))
    savecsv(CODE/'commands.csv',commands)
    with Jsonl(dest,'runtime_logs') as log:
        for cmd in commands:
            text=sanitize((O/'logs'/cmd['tag']).read_text(errors='replace'))
            for i in range(0,len(text),65536):log.write(dict(tag=cmd['tag'],rc=cmd['rc'],part=i//65536,text=text[i:i+65536]))
    for name in ('resources','notifications'):
        with Jsonl(dest,name) as log:
            for r in json_stream(O/(name+'.jsonl')):log.write(clean(r))
    with Jsonl(dest/'plan','placements') as log:
        for p in sorted((O/'allocations').glob('*.json')):log.write(clean(js(p)))
        for p in sorted((O/'dispatch/train').glob('p*.json')):log.write(clean(js(p)))
    savecsv(dest/'plan/reuse.csv',[dict(head=j['head'],run=j['run'],step=j['step'],source=j['source'],origin='p17_18/results/P17b') for j in rows('heads') if j['source']=='P17b'])
    cfg=dict(training_paths=22,optimizer_budget=5080,snapshots=[100,260],snapshot_heads='CSV head->source/run/step; no optimizer reset at 100',
       world=2,per_rank_slots=4,denominator=8,clip=1.,cap=0.,init='RC102',
       layers='23-27,norm,action_out_proj',dtype='BF16 compute, FP32 master',optimizer='AdamW zero weight decay',
       clock='original 3000-step learn.rate(k,cfg), warm80 peak8e-6',noise='denoising_ids(4,k)',
       rng='seed + 1009*k + 1000003*rank',terms=['C','D','V','I','P'],
       slots='p19_20.slots.materialize; actual full samples; common per-rank padding_group',
       early='p19_20.slots.target; original expert program at canonical frame38',
       masks='CSV active; zero/solo still forward all four local slots; global denominator8',
       native='full ten-step FM, original history and seed, no virtual/expert/handoff',
       routine_inspection_seconds=600,sampler='discrete snapshots; no continuous utilization claim',
       jsonl_uncompressed_limit=2*1024**2)
    write(CODE/'config.json',cfg)
    print('raw_export_complete',flush=True)

if __name__=='__main__':
    with claim(O/'export'):main()
