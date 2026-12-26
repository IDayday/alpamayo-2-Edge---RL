"""Training-only capture admission and native retained-row construction."""
from cache import *
from research.reference.supervision import response_rows
from research.compatibility.p789.results.scripts.encode import context
import shutil,numpy as np


def terminal(job):
    path=O/'native'/job/'result.json'
    return js(path) if path.exists() else None

def trial_info(job):
    directory=O/'native'/job['job'];result=js(directory/'result.json')
    if result['status'] not in ('done',):raise RuntimeError('capture status '+result['status'])
    if result.get('rc') or result.get('fallback'):raise RuntimeError('capture runtime/fallback')
    out=next(p for p in sorted(directory.iterdir(),reverse=True) if p.is_dir() and (p/'results/navsafe_metrics.json').exists())
    ticks={int(r['frame']):r for r in lines(out/'ticks.jsonl')}
    queries={int(r['frame']):r for r in lines(out/'queries.jsonl')}
    frames=[]
    for f in sorted(queries):
        if f<8 or (f-8)%5:continue
        if all(k in ticks for k in range(f,f+5)):
            if not (out/'encoded'/f'{f}.pt').exists():raise RuntimeError('missing captured native input at '+str(f))
            frames.append(f)
    return dict(job=job['job'],rep=int(job['rep']),success=int(result['success']),goal=int(result['goal']),
                contacts=int(result['contacts']),fallback=int(result['fallback']),status=result['status'],valid_frames=frames),out,ticks


def fallback(job):
    arm='Stop' if job['group']=='D2' else 'Peers'
    return next(j for j in rows('train') if j['group']==job['group'] and j['seed']==job['seed'] and j['arm']==arm)['run']

def alias_run(job,source_run,reason,source_job=None):
    directory=O/'train'/job['run'];directory.mkdir(exist_ok=True)
    write(directory/'alias.json',dict(run=job['run'],source_run=source_run,source_job=source_job,reason=reason,time=time.time()))
    mark(directory,job,'train','referenced',0,0)


def process(capture):
    directory=O/'capture'/capture['capture_id'];directory.mkdir(exist_ok=True)
    if (directory/'gate.json').exists():return False
    tasks=[j for j in rows('episodes') if j['stage']=='Capture' and j['capture_id']==capture['capture_id']]
    if not all(terminal(j['job']) is not None for j in tasks):return False
    dependent=[j for j in rows('train') if j['capture_id']==capture['capture_id']]
    with claim(directory):
        if (directory/'gate.json').exists():return False
        trials=[];storage={}
        try:
            for job in tasks:
                trial,out,ticks=trial_info(job);trials.append(trial);storage[job['job']]=(out,ticks)
            selection=anchor(capture,trials)
            if selection is None:
                for job in dependent:alias_run(job,fallback(job),'capture gate not triggered')
                write(directory/'gate.json',dict(capture_id=capture['capture_id'],gate=0,status='not_triggered',trials=trials,selection=None,time=time.time()))
                print('capture_gate',capture['capture_id'],0,flush=True)
                return True
            out,ticks=storage[selection['job']]
            mapped={}
            for f,r in ticks.items():
                pre=r['pre']
                scalar=lambda x:float(np.asarray(x).reshape(-1)[0])
                mapped[f]=dict(position=list(pre['position'][:2]),heading=scalar(pre['heading']),
                     speed=scalar(pre['speed']),angle=float(r['controller_pre']),
                     action=list(r['action'][:2]),control=r['control'])
            live=O/'live'/('live_'+capture['capture_id']);live.mkdir(exist_ok=True)
            exported=[]
            for frame in sorted(set(selection['window']+selection['span'])):
                o=torch.load(out/'encoded'/f'{frame}.pt',map_location='cpu',weights_only=True,mmap=True)
                if o['source_job']!=selection['job'] or o['source_head']!=capture['head']:
                    raise RuntimeError('capture source changed')
                ctx=context(mapped,frame)
                _,_,alpha,base,reliability=response_rows(o['native'],o['feat'][None],learn.state(o)[None],
                       torch.tensor([ctx],dtype=torch.float64),torch.tensor([False]),torch.tensor([1.],dtype=torch.float64))
                name='live_'+capture['capture_id']+'/'+str(frame)
                key='live_'+capture['capture_id']+'@'+str(frame)
                destination=O/'live'/(name+'.pt')
                if not destination.exists():shutil.copyfile(out/'encoded'/f'{frame}.pt',destination)
                row=dict(owner='live_'+capture['capture_id'],name=name,f=frame,role='retain',
                         ctx=ctx,alpha=alpha[0].tolist(),base=base[0].tolist(),n=int(o['n']),
                         prob=1.,source_job=selection['job'],source_head=capture['head'],supervision='student_behavior_retention')
                write(O/'live'/(key+'.json'),row)
                exported.append(dict(capture_id=capture['capture_id'],frame=frame,row=key,n=int(o['n']),
                     ctx=ctx,alpha=row['alpha'],base=row['base'],source_job=selection['job'],source_head=capture['head'],
                     supervision='retain',window=frame in selection['window'],span=frame in selection['span']))
            savecsv(directory/'live_rows.csv',exported)
            if selection['window']==selection['span']:
                window=next(j for j in dependent if j['rule']=='window')
                span=next(j for j in dependent if j['rule']=='span')
                alias_run(span,window['run'],'identical selected input sequence',selection['job'])
            write(directory/'gate.json',dict(capture_id=capture['capture_id'],gate=1,status='triggered',trials=trials,
                 selection=selection,source_head=capture['head'],time=time.time()))
            print('capture_gate',capture['capture_id'],1,selection['job'],flush=True)
        except Exception as exc:
            reason=type(exc).__name__+': '+str(exc)
            for job in dependent:
                d=O/'train'/job['run'];d.mkdir(exist_ok=True)
                write(d/'blocked.json',dict(run=job['run'],reason=reason,time=time.time()))
                mark(d,job,'train','blocked',0,0)
            write(directory/'gate.json',dict(capture_id=capture['capture_id'],status='blocked',reason=reason,trials=trials,time=time.time()))
            print('capture_blocked',capture['capture_id'],reason,flush=True)
        return True


def main():
    for capture in rows('capture'):process(capture)

if __name__=='__main__':main()
