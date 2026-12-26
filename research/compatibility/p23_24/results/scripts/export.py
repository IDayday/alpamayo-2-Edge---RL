"""Export executed raw records; no outcome comparison or research analysis."""
from jobs import *
from archive import Jsonl
from contextlib import ExitStack
import gzip,shutil,re,math

dest=Path(os.environ['OUT']);statuses=[];actors={}
case_names=tuple(cases().items())

def sanitize(text):
    for key in sorted(('OLD2122','OLD1920','OLD1718','OLD1516','OLD1314','OLD1012','OLD789','OLD456','OLD','CODE','O','Y','H15','H','R','P'),key=lambda k:-len(os.environ[k])):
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
            step=100 if stage=='P24start' else 260
            d=O/'fm4'/stage/str(step)/row['row'];statuses.append(dict(js(d/'status.json'),step=step))
            for r in js(d/'samples.json'):
                if r['head'] in names:log.write(clean(dict(r,stage=stage)))
    if references:savecsv(out/'references.csv',clean(references))


def main():
    shutil.copytree(O/'plan',dest/'plan',dirs_exist_ok=True)
    blocked_runs=[js(p) for p in (O/'train').glob('*/blocked.json')]
    if blocked_runs:savecsv(dest/'plan/blocked.csv',clean(blocked_runs))
    for stage in ('Capture','Mechanism','Risk','Repeat'):
        (dest/stage).mkdir(exist_ok=True);closed(stage)
    for stage in ('P23','P24start','P24'):measurements(stage)
    with Jsonl(dest/'Capture','gates') as log:
        for j in rows('capture'):log.write(clean(js(O/'capture'/j['capture_id']/'gate.json')))
    with Jsonl(dest/'Capture','live_rows') as log:
        for path in (O/'capture').glob('*/live_rows.csv'):
            for row in read(path):log.write(clean(row))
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
    savecsv(dest/'plan/reuse.csv',[dict(head=j['head'],run=j['run'],step=j['step'],source=j['source'],origin='p19_20/results' if j['source']=='OLD1920' else 'p21_22/results') for j in rows('heads') if j['source']!='new'])
    aliases=[reference(js(p)) for p in (O/'train').glob('*/alias.json')]
    if aliases:savecsv(dest/'plan/aliases.csv',aliases)
    with Jsonl(dest/'Capture','source_rows') as log:
        for p in (O/'sources').glob('*/rows.json'):
            for r in js(p):log.write(clean(r))
    source_records=[js(p) for p in (O/'sources').glob('*/source.json')]
    if source_records:savecsv(dest/'plan/sources_executed.csv',clean(source_records))
    cfg=dict(maximum_optimizer_updates=3880,old_prefix_continuations=15,new_prefixes=2,prefix_continuations=8,
       prefixes='P24start k1..100 once per seed; shared model/master/AdamW/rank RNG',
       old_initialization='OLD1920 original step100 full states; P23 k101..260',
       fresh_initialization='RC102 for prefix only; P24 restores same-run prefix100 states',
       inherited='master, published parameters, AdamW moments/internal step, mode and per-rank RNG',
       world=2,slots_per_rank=4,denominator=8,clip=1.,cap=0.,
       clock='original 3000-step clock; Slow multiplies rate by 0.5',
       rng='seed + 1009*k + 1000003*rank',noise='denoising_ids(4,k)',terms=['C','D','V','I','P'],
       old_sources='sources.csv only; prior Capture ticks and encoded inputs; no evaluation trajectory training',
       source_labels='provenance only; all replay rows are retain, repair=False, mass=1',
       loss='C + 0.55 V + 0.45 D + 0.05 P; one forward per logical slot',
       actions='sampling_seeds: global frame+eval_seed unchanged; only FM generator adds action_offset',
       action_offsets=[0,11003,22007],fm4_action_seeds=[62001,62002,62003,62004],
       gate='four new capture tasks, fixed anchor; nontriggered Span/Blend reuse Peers',
       references='match stage/case/seed/action_offset/rep; without a Peers row the first alias runs Peers once',
       routine_inspection_seconds=600,sampler='discrete snapshots; no continuous-utilization claim',
       jsonl_uncompressed_limit=2*1024**2)
    write(CODE/'config.json',cfg)
    print('raw_export_complete',flush=True)

if __name__=='__main__':
    with claim(O/'export'):main()
