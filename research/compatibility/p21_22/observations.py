"""Research only. Summarize existing public P19-20 raw observations. No model calls."""
from pathlib import Path
from collections import defaultdict
import json
import gzip
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
C = HERE.parent
R = C/'p19_20/results'
OUT = HERE/'observed'


def rows(directory, pattern):
    for f in sorted(directory.glob(pattern)):
        with gzip.open(f,'rt') as stream:
            yield from map(json.loads,stream)


def save(t, name):
    t.to_csv(OUT/(name+'.csv'),index=False,float_format='%.9g')


def outcomes():
    t=pd.concat([pd.read_csv(f) for f in sorted(R.glob('P*/episodes.csv'))],ignore_index=True)
    for col,why in [('fault','contact_at_fault'),('off','off_drivable'),('other','contact_not_at_fault')]:
        t[col]=t.termination.eq(why).astype(int)
    t['strict']=(t.success.eq(1)&t.goal.eq(1)&t.contacts.eq(0)).astype(int)
    keys=['stage','step','purpose','arm']
    for tag,idx in [('total',keys),('per_case',keys+['train_seed','case'])]:
        save(t.groupby(idx).agg(n=('job','size'),success=('success','sum'),strict=('strict','sum'),
            DS=('DS','mean'),route=('route','mean'),fault=('fault','sum'),off=('off','sum'),
            other=('other','sum'),end=('terminal_frame','mean')).reset_index(),tag)
    pairs=[]
    q=t[t.stage.isin(['P19b','P20a','P20c'])]
    for (stage,purpose,seed),g in q.groupby(['stage','purpose','train_seed']):
        for x,y in [('A','Z'),('B','Z'),('A','B'),('EA','A'),('EB','B'),('EA','EB')]:
            u=g.pivot(index=['case','rep'],columns='arm',values='success')
            if x not in u or y not in u:
                continue
            d=u[x]-u[y]
            per_case=d.groupby('case').sum()
            pairs.append(dict(stage=stage,purpose=purpose,seed=seed,contrast=x+'-'+y,n=len(d),
                left=u[x].sum(),right=u[y].sum(),gain=(d>0).sum(),loss=(d<0).sum(),
                gain_after_case_aggregation=per_case.clip(lower=0).sum(),
                loss_after_case_aggregation=-per_case.clip(upper=0).sum(),net=d.sum()))
    save(pd.DataFrame(pairs),'contrasts')
    p=pd.read_csv(C/'p17_18/results/P17b/episodes.csv')
    common=['head','case','rep']
    keep=common+['success','terminal_frame','termination']
    save(t[t.stage=='P19a'][keep].merge(p[keep],on=common,suffixes=('_19','_17')),'repeat')
    return t


def exposure():
    out=[]
    for p in [C/'p17_18/results/P17b',*sorted(R.glob('P*/'))]:
        if p.name=='P20c':
            continue
        g=pd.read_csv(p/'slots.csv.gz')
        g=g[g.is_donor==1].copy()
        for run,v in g.groupby('run'):
            for k in [100,260]:
                if k>v.k.max():
                    continue
                z=v[v.k<=k]
                for row,sub in z.groupby('row'):
                    out.append(dict(run=run,k=k,row=row,frame=int(row.split('@')[1]),
                        role=sub.iloc[0]['sample'],slots=len(sub)))
    save(pd.DataFrame(out),'exposure')


def dense():
    fields=['run','head','step','branch','frame','prob','C','loss']
    rec=[]
    for z in rows(R,'P*/dense*.gz'):
        if z['role']!='repair':
            continue
        rec.append(dict(**{k:z[k] for k in fields},steer=np.mean(np.array(z['cmd'])[:,0]),
                        target_steer=np.mean(np.array(z['target'])[::2]),
                        target_long=np.mean(np.array(z['target'])[1::2])))
    keys=['run','head','step','branch']
    f=pd.DataFrame(rec).groupby(keys+['frame']).mean().reset_index()
    for b in ['c080-8','c031-6']:
        sub=f[f.branch==b]
        if b=='c080-8':
            sub=sub[sub.run.str.endswith('_B')]
        save(sub, 'frames_'+b.split('-')[0])
    save(f[(f.branch.str.startswith('c152-')) &
           (f.frame==f.groupby(keys).frame.transform('min'))],'entry_c152')
    for tag in ['loss','C']:
        f[tag]*=f.prob
    g=f.groupby(keys)[['loss','C','prob']].sum()
    save(g[['loss','C']].div(g.prob,axis=0).reset_index(),'dense')


def distances(t):
    pos={(z['job'],z['frame']): np.asarray(z['pre']['position'][:2])
         for z in rows(R,'P20*/ticks*.gz')}
    output=[]
    for case,a,b,k,l,frames in [('c031','A','B',260,260,[8,63,93,128,138,173]),
                                ('c031','EA','EB',260,260,[8,63,93,128,138,173]),
                                ('c157','A','Z',260,260,[8,23,33,43]),
                                ('c157','B','Z',260,260,[8,23,33,43]),
                                ('c080','B','B',100,260,[8,43,63,83,113,133,153,163])]:
        for (seed,rep),g in t[(t.case==case)&t.stage.str.startswith('P20')].groupby(['train_seed','rep']):
            def obs(arm,step):
                return g[(g.arm==arm)&(g.step==step)].iloc[0]
            x,y=obs(a,k),obs(b,l)
            for f in frames:
                if (x.job,f) not in pos or (y.job,f) not in pos:
                    continue
                output.append(dict(case=case,contrast=f'{a}{k}-{b}{l}',seed=seed,rep=rep,frame=f,
                    left_success=x.success,right_success=y.success,
                    position_gap_m=np.linalg.norm(pos[x.job,f]-pos[y.job,f])))
    save(pd.DataFrame(output),'position')


def fm4(t):
    data=defaultdict(dict)
    for p in [C/'p789/results/P9',C/'p17_18/results/P17b',*sorted(R.glob('P*/'))]:
        for z in rows(p,'fm4*.gz'):
            if z['head'].startswith('p9_'):
                continue
            v=np.array(z['cmd'])
            m=np.r_[1,z['valid'],z['valid']]
            sc=np.array([0.8]+[.085]*5+[.15]*5)
            wt=np.array([.25]+[.1]*5+[.05]*5)*m
            data[z['head']][z['case'],z['frame'],z['seed']]=np.r_[z['speed'],v[:,0],v[:,1]]/sc*np.sqrt(wt/wt.sum())
    def mat(h):
        return np.array([data[h][k] for k in sorted(data['root'])]).reshape(12,4,4,-1)
    def dist(x,y):
        return np.linalg.norm(x[...,None,:]-y[...,None,:,:],axis=-1).mean(axis=(-2,-1))
    def four(h):
        a,b=mat(h),mat('root')
        p=((a-b)**2).sum(-1).mean(axis=(1,2))
        e=(2*dist(a,b)-dist(a,a)-dist(b,b)).mean(axis=-1)
        return np.array([p.mean(),np.quantile(p,.9),e.mean(),np.quantile(e,.9)])
    out=[]
    for (stage,seed,k),g in t[t.stage!='P20c'].groupby(['stage','train_seed','step']):
        scores={row.arm:four(row.head) for row in g.drop_duplicates('head').itertuples()}
        for arm,v in scores.items():
            out.append(dict(stage=stage,seed=seed,step=k,arm=arm,paired_mse=v[0],mse_p90=v[1],
                   energy_v=v[2],energy_p90=v[3],
                   **{'max_pct_vs_'+a:max(200*abs(v-u)/(v+u)) for a,u in scores.items()}))
    save(pd.DataFrame(out),'fm4')


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    t=outcomes()
    exposure()
    dense()
    distances(t)
    fm4(t)
