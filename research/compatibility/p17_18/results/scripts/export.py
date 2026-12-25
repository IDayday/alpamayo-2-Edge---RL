"""Export executed raw records; no outcome comparison or research analysis."""
from jobs import *
from archive import Jsonl
from contextlib import ExitStack
import gzip,shutil,re,math

dest=Path(os.environ['OUT']);statuses=[];actors={}
case_names=tuple(cases().items())

def sanitize(text):
    for key in sorted(('OLD1516','OLD1314','OLD1012','OLD789','OLD456','OLD','CODE','O','Y','H15','H','R','P'),key=lambda k:-len(os.environ[k])):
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
    out=dest/stage;checkpoints=[]
    with ExitStack() as stack:
        streams={k:stack.enter_context(Jsonl(out,k)) for k in ('steps','block_trials','probe_rows','decisions')}
        slots=[]
        for job in rows('train'):
            if job['stage']!=stage:continue
            d=O/'train'/job['head'];slots.extend(clean(read(d/'slots.csv')))
            statuses.append(dict(js(d/'status.json'),**js(d/'progress.json')))
            decisions=list(json_stream(d/'decisions.jsonl'));picks={r['block']:r['pick'] for r in decisions}
            for k in (50,100):checkpoints.append(dict(head=job['head'],step=k,init='RC102',source='new',rank_rng='per-rank CPU/CUDA/Python/NumPy',padding_ref=job['padding_ref']))
            paths=sorted(d.glob('steps-*.jsonl')) if job['arm'] not in ('L','G') else sorted(d.glob('trials/*/*/raw_steps.jsonl'))
            for p in paths:
                for r in lines(p):
                    r.update(committed=(True if job['arm'] not in ('L','G') else picks.get(r['block'])==r['trial']))
                    streams['steps'].write(clean(r))
            for r in decisions:
                r.update(step=10*r['block'],trial=r['pick'],committed=True)
                streams['decisions'].write(clean(r))
            for r in json_stream(d/'block_trials.jsonl'):
                r.update(step=10*r['block'],committed=r['selected'])
                r['costs']=js(d/'trials'/str(r['block'])/r['trial']/'costs.json')
                streams['block_trials'].write(clean(r))
            for r in json_stream(d/'probe_rows.jsonl'):
                r.update(step=0 if r['trial']=='root' else 10*r['block'],committed=picks.get(r['block'])==r['trial'])
                streams['probe_rows'].write(clean(r))
    with gzip.open(out/'slots.csv.gz','wt',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(slots[0]),lineterminator='\n');w.writeheader();w.writerows(slots)
    savecsv(out/'checkpoints.csv',checkpoints)
    with Jsonl(out,'dense') as log:
        for i,j in enumerate(rows('dense')):
            if j['stage']!=stage:continue
            d=O/'dense/rows'/str(i);statuses.append(dict(js(d/'status.json'),task=i))
            for phase in range(10):
                for r in lines(d/f'{phase}.jsonl'):log.write(clean(dict(task=i,**r)))
    names={j['head'] for j in rows('fm4') if j['stage']==stage}
    with Jsonl(out,'fm4') as log:
        for row in rows('keep'):
            d=O/'fm4'/stage/row['row'];statuses.append(js(d/'status.json'))
            for r in js(d/'samples.json'):
                if r['head'] in names:log.write(clean(dict(r,stage=stage,step=100)))


def main():
    shutil.copytree(O/'plan',dest/'plan',dirs_exist_ok=True)
    for stage in ('P17a','P17b','P18a','P18b'):closed(stage);measurements(stage)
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
    savecsv(dest/'plan/reuse.csv',[dict(head=j['head'],source=j['source'],origin=('p13_14/results/'+('P14b' if j['group']=='D1' else 'P14a')) if j['source']=='P14' else 'p15_16/results/P16b',dense='dense*.jsonl.gz',fm4='fm4*.jsonl.gz') for j in rows('heads') if j['source']!='new'])
    with Jsonl(dest/'plan','root_probe_reuse') as log:
        for r in js(O/'root_probes.json'):log.write(r)
    cfg=dict(initial_training_source='train_initial.py, launched as train.py; train.py also supports atomic committed checkpoint pointers',train_heads=22,committed_steps=2200,optimizer_budget=4600,world=2,per_rank_slots=4,denominator=8,
             init='RC102',layers='23-27,norm,action_out_proj',dtype='BF16 compute, FP32 master',optimizer='AdamW, zero weight decay',
             clock='original learn.rate(k,cfg), steps 1..100, warm80, peak8e-6',noise='denoising_ids(4,k)',
             terms=['C','D','V','I','P'],arms='policy.paired_slots,weights,probes,phases,choose',branch_order=['Z','A','U','B'],
             state='FP32 master, deterministic BF16 publication, AdamW moments and step, mode, clock, per-rank RNG',
             rng_extra='independent restored context',probe='repair C only; paired phases; no autonomous outcomes',
             native='ten-step full, original seeds and history, no virtual hooks',routine_inspection_seconds=600,
             sampler='discrete snapshots; no claim of continuous utilization',traffic_actor_export_radius_m=50,jsonl_uncompressed_limit=2*1024**2)
    write(CODE/'config.json',cfg)
    print('raw_export_complete',flush=True)

if __name__=='__main__':
    with claim(O/'export'):main()
