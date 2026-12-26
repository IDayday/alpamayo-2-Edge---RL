"""Export executed raw records; no outcome comparison or research analysis."""
from jobs import *
from archive import Jsonl
from contextlib import ExitStack
import gzip,shutil,re,math

dest=Path(os.environ['OUT']);statuses=[];actors={}
case_names=tuple(cases().items())

def sanitize(text):
    for key in sorted(('OLD2526','OLD2324','OLD2122','OLD1920','OLD1718','OLD1516','OLD1314','OLD1012','OLD789','OLD456','OLD','CODE','O','Y','H15','H','R','P'),key=lambda k:-len(os.environ[k])):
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

def reference(row):
    row=dict(row)
    if row.get('source_run'):
        row['source_head']=next(j['head'] for j in rows('heads') if j['run']==row['source_run'] and int(j['step'])==260)
        row['step']=260
    return row


def closed(stage):
    out=dest/stage;out.mkdir(exist_ok=True);episodes=[];dispatch=[]
    with ExitStack() as stack:
        streams={k:stack.enter_context(Jsonl(out,k)) for k in ('queries','ticks','events','errors')}
        for j in rows('episodes'):
            if j['stage']!=stage:continue
            directory=O/'native'/j['job'];result=js(directory/'result.json')
            if result['status']=='referenced':
                original=result
                donor=js(O/'native'/result['source_job']/'result.json')
                result=dict(donor,**{k:v for k,v in j.items() if k not in ('status',)})
                result.update(status='referenced',source_status=donor['status'],source_job=original['source_job'],source_head=original['source_head'],reason=original['reason'])
                streams['events'].write(dict(job=j['job'],event='evaluation_reference',source_job=original['source_job'],source_head=original['source_head']))
            if alias(spec(j['head'])['run']):
                a=alias(spec(j['head'])['run']);result.update(capture_id=a['capture_id'],gate=a['gate'],source_run=a['source_run'],source_head=a['source_head'])
            episodes.append(result)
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
    out=dest/stage;out.mkdir(exist_ok=True);slots=[];snapshots=[];references=[];initializations=[]
    with Jsonl(out,'steps') as log:
        for job in rows('train'):
            if job['stage']!=stage:continue
            d=O/'train'/job['run'];statuses.append(js(d/'status.json'))
            if alias(job['run']):
                references.append(reference(alias(job['run'])));continue
            if blocked(job['run']):continue
            slots.extend(clean(read(d/'slots.csv')))
            initializations.append(js(d/'initialization.json'))
            for path in sorted(d.glob('steps_rank*.jsonl')):
                for r in lines(path):log.write(clean(dict(r,attempt_file=path.name)))
            end=int(job['steps']);snapshots.append(dict(js(d/f'snapshot_{end}.json'),init_run=job['init_run'],init_step=int(job['init_step']),
                  first_update=int(job['init_step'])+1,template=job['template'],init_source=job['init_source'],
                  weights=f"train/{job['run']}/{end}.pt",continuity='single fresh RC102 prefix' if job['init_source']=='RC102' else 'restored master, published parameters, AdamW, RNG, original clock'))
    if slots:
        with gzip.open(out/'slots.csv.gz','wt',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in slots for k in r)),lineterminator='\n')
            w.writeheader();w.writerows(slots)
    if snapshots:savecsv(out/'checkpoints.csv',snapshots)
    if initializations:savecsv(out/'initializations.csv',initializations)
    with Jsonl(out,'dense') as log:
        for i,j in enumerate(rows('dense')):
            if j['stage']!=stage:continue
            d=O/'dense/rows'/str(i);statuses.append(dict(js(d/'status.json'),task=i,step=int(j['step'])))
            if alias(spec(j['head'])['run']):
                references.append(reference(dict(js(d/'reuse.json'),kind='dense',task=i)));continue
            if blocked(j['head']):continue
            for phase in range(10):
                for r in lines(d/f'{phase}.jsonl'):log.write(clean(dict(task=i,run=spec(j['head'])['run'],**r)))
    names={j['head'] for j in rows('fm4') if j['stage']==stage and not blocked(j['head']) and not alias(spec(j['head'])['run'])}
    with Jsonl(out,'fm4') as log:
        for row in rows('keep'):
            step=100 if stage=='Prefix' else 260
            d=O/'fm4'/stage/str(step)/row['row'];statuses.append(dict(js(d/'status.json'),step=step))
            for r in js(d/'samples.json'):
                if r['head'] in names:log.write(clean(dict(r,stage=stage)))
    if references:savecsv(out/'references.csv',clean(references))


def main():
    shutil.copytree(O/'plan',dest/'plan',dirs_exist_ok=True)
    blocked_runs=[js(p) for p in (O/'train').glob('*/blocked.json')]
    if blocked_runs:savecsv(dest/'plan/blocked.csv',clean(blocked_runs))
    for stage in ('P27','P28','Risk','Reset','Root'):
        (dest/stage).mkdir(exist_ok=True);closed(stage)
    for stage in ('Prefix','Fit'):measurements(stage)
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
    for name in ('resources','notifications','archive_commands'):
        with Jsonl(dest,name) as log:
            for r in json_stream(O/(name+'.jsonl')):log.write(clean(r))
    with Jsonl(dest/'plan','placements') as log:
        for p in sorted((O/'allocations').glob('*.json')):log.write(clean(js(p)))
        for p in sorted((O/'dispatch/train').glob('p*.json')):log.write(clean(js(p)))
    savecsv(dest/'plan/reuse.csv',[dict(head=j['head'],run=j['run'],step=j['step'],source=j['source'],origin={'OLD1920':'p19_20/results','OLD2122':'p21_22/results','OLD2324':'p23_24/results','OLD2526':'p25_26/results','RC102':'RC102'}[j['source']]) for j in rows('heads') if j['source']!='new'])
    with Jsonl(dest/'plan','alternate_paths') as log:
        for branch in rows('panel'):
            for item in js(O/'cache_inputs'/(branch['branch']+'.json')):
                log.write(clean(js(alternate_path(item['name']).with_suffix('.json'))))
    with Jsonl(dest,'recoveries') as log:
        for r in json_stream(O/'recoveries.jsonl'):log.write(clean(r))
    (dest/'Probe').mkdir(exist_ok=True)
    with Jsonl(dest/'Probe','samples') as log:
        for i,j in enumerate(rows('probe')):
            d=O/'probe/rows'/str(i)
            log.write(clean(dict(task=i,**js(d/'result.json'))))
            statuses.append(dict(js(d/'status.json'),task=i))
    savecsv(dest/'status.csv',statuses)
    savecsv(dest/'plan/fm4_root_references.csv',[dict(row=j['row'],head='root',action_seeds='62001 62002 62003 62004',source='existing Stage1.5 B/samples root FM4 records') for j in rows('keep')])
    cfg=dict(maximum_optimizer_updates=3600,prefix_paths=4,prefix_updates=100,fit_paths=20,fit_updates=160,
       initialization='RC102 once per Prefix; Fit restores own shared Prefix100 master, parameters, AdamW, clock, mode and rank RNG',
       schedule='p27_28.slots.materialize; full260 same draws per group/seed, sliced 1..100 and 101..260',
       world=2,slots_per_rank=4,denominator=8,clip=1.,cap=0.,clock='original 3000-step schedule; only Slow Fit times0.5',
       rng='seed + 1009*k + 1000003*rank; extra differentiable forward forks/restores torch RNG',
       phases='denoising_ids(4,k), paired paths share IDs',
       training_streams='path0 original RC102 features; path1 same complete original training condition, frame+460003, native10 steps',
       shared_cache='unique parent, owner, original name/frame and action stream; second native path built once across seeds and arms',
       losses=dict(ordinary='C + 0.065(D+V) + 0.15I',retain='C+0.55V+0.45D+0.05P',Mean='(C0+C1)/2 + (G0+G1)/2',Coin='w*C0+(1-w)*C1+(G0+G1)/2, w=.25+.5*fixed_coin',Tail='(C0+C1)/2+.25*abs(C0-C1)+(G0+G1)/2'),
       P27='same weights; only independent FM generator prefix/suffix offsets change at query58; global frame and all histories unchanged',
       simulation_jobs=298,static_probes=208,probe_offsets=[730001,750007],training_offset=460003,
       fm4_seeds=[62001,62002,62003,62004],routine_inspection_seconds=600,
       sampler='existing discrete snapshots; no continuous-utilization claim',jsonl_uncompressed_limit=2*1024**2)
    write(CODE/'config.json',cfg)
    print('raw_export_complete',flush=True)

if __name__=='__main__':
    with claim(O/'export'):main()
