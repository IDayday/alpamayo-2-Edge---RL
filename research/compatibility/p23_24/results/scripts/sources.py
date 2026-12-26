"""Extract only the exact prior Capture rows named by committed sources.csv."""
from cache import *
from research.reference.supervision import response_rows
from research.compatibility.p789.results.scripts.encode import context
import numpy as np


def build(specification):
    ident=specification['id'];directory=O/'sources'/ident;directory.mkdir(exist_ok=True)
    with claim(directory):
        if (directory/'source.json').exists():return
        try:
            job=specification['source_job']
            out=next(p for p in sorted((OLD2122/'native'/job).iterdir(),reverse=True) if p.is_dir() and (p/'results/navsafe_metrics.json').exists())
            ticks={int(r['frame']):r for r in lines(out/'ticks.jsonl')}
            mapped={}
            scalar=lambda x:float(np.asarray(x).reshape(-1)[0])
            for f,r in ticks.items():
                pre=r['pre'];mapped[f]=dict(position=list(pre['position'][:2]),heading=scalar(pre['heading']),
                    speed=scalar(pre['speed']),angle=float(r['controller_pre']),action=list(r['action'][:2]),control=r['control'])
            records=[]
            for frame in map(int,specification['extra_frames'].split()):
                path=out/'encoded'/f'{frame}.pt'
                data=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
                if data['source_job']!=job or data['source_head']!=specification['source_head']:raise RuntimeError('Capture provenance mismatch')
                ctx=context(mapped,frame)
                _,_,alpha,base,_=response_rows(data['native'],data['feat'][None],learn.state(data)[None],
                    torch.tensor([ctx],dtype=torch.float64),torch.tensor([False]),torch.tensor([1.],dtype=torch.float64))
                name='live_'+ident+'/'+str(frame);key='live_'+ident+'@'+str(frame)
                feature_path=O/'live'/(name+'.pt');feature_path.parent.mkdir(exist_ok=True)
                if not feature_path.exists():feature_path.symlink_to(path)
                row=dict(owner='live_'+ident,name=name,f=frame,role='retain',ctx=ctx,
                    alpha=alpha[0].tolist(),base=base[0].tolist(),n=int(data['n']),prob=1.,
                    source_job=job,source_head=specification['source_head'],supervision='student_behavior_retention')
                write(O/'live'/(key+'.json'),row)
                records.append(dict(id=ident,row=key,frame=frame,n=int(data['n']),ctx=ctx,
                    alpha=row['alpha'],base=row['base'],source_job=job,source_head=specification['source_head'],
                    pre=ticks[frame]['pre'],ticks=[ticks[k] for k in range(frame,frame+5)],supervision='retain'))
            write(directory/'rows.json',records)
            write(directory/'source.json',dict(specification,state='ready',frames=list(map(int,specification['extra_frames'].split())),time=time.time()))
            print('source_rows_ready',ident,flush=True)
        except Exception as exc:
            reason=type(exc).__name__+': '+str(exc)
            write(directory/'source.json',dict(specification,state='blocked',reason=reason,time=time.time()))
            for j in rows('train'):
                if j['capture_id']!=ident or (j['rule']!='first' and j['rule']!='live_pre'):continue
                d=O/'train'/j['run'];d.mkdir(exist_ok=True)
                write(d/'blocked.json',dict(run=j['run'],reason=reason,time=time.time()));mark(d,j,'train','blocked',0,0)
            print('source_blocked',ident,reason,flush=True)

if __name__=='__main__':
    for source in rows('sources'):build(source)
