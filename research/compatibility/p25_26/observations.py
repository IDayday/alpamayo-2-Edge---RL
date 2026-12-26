"""Research-only reductions of the archived P23–P24 logs. Never used by dispatch."""
from pathlib import Path
from collections import defaultdict
import gzip
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
C = HERE.parent
R = C/'p23_24/results'
OLD = C/'p21_22/results'
EARLY = C/'p19_20/results'
OUT = HERE/'observed'
REF = {'c031': 'capture_D2_1222245_c031_training_r1_p1',
       'c080': 'capture_D3_1222244_c080_training_r2_p1'}


def stream(root, pattern):
    for p in sorted(root.glob(pattern)):
        with gzip.open(p, 'rt') as f:
            yield from map(json.loads, f)


def save(x, name):
    pd.DataFrame(x).to_csv(OUT/(name+'.csv'), index=False, float_format='%.9g')


def outcomes():
    x = pd.concat([pd.read_csv(R/p/'episodes.csv') for p in
                   ('Capture','Mechanism','Risk','Repeat')], ignore_index=True)
    x['noise'] = np.where(x.action_offset == 0, 'original', 'new')
    x['ref'] = x.status.eq('referenced').astype(int)
    x['clean_goal'] = (x.goal.eq(1)&x.contacts.eq(0)).astype(int)
    x['strict'] = (x.clean_goal.eq(1)&x.success.eq(1)).astype(int)
    for c,t in [('fault','contact_at_fault'),('other','contact_not_at_fault'),('off','off_drivable')]:
        x[c] = x.termination.eq(t).astype(int)
    x['physical'] = np.where((x.stage=='Repeat')&x.arm.isin(['Span','Blend']), 'Peers', x.arm)
    key = ['stage','group','case','arm','physical','noise']
    save(x.groupby(key).agg(n=('job','size'),refs=('ref','sum'),success=('success','sum'),
         strict=('strict','sum'),clean_goal=('clean_goal','sum'),DS=('DS','mean'),route=('route','mean'),
         fault=('fault','sum'),other=('other','sum'),off=('off','sum')).reset_index(), 'outcomes')
    z = x[x.purpose=='primary'].copy()
    save(z.pivot(index=['case','train_seed','action_offset'],columns='arm',
                 values='success').reset_index(), 'cells')
    out = []
    for (stage,case,noise),g in z.groupby(['stage','case','noise']):
        base = 'Z100' if case=='c031' else 'B100'
        for arm,a in g.groupby('arm'):
            if arm==base or (case=='c031' and arm in ('AA','BB','AZ')):
                continue
            pairs = a.merge(g[g.arm==base], on=['train_seed','action_offset'])
            i,j = pairs.success_y, pairs.success_x
            out.append(dict(stage=stage,case=case,noise=noise,start=base,arm=arm,n=len(i),
                            refs=a.ref.sum(),early=i.sum(),kept=(i*j).sum(),lost=(i*(1-j)).sum(),
                            gained=((1-i)*j).sum(),missed=((1-i)*(1-j)).sum()))
    save(out, 'transitions')
    return z[z.ref==0]


def geometry(z):
    ticks = {}
    for path,pat in [(OLD,'Capture/ticks*.gz'),(R,'Mechanism/ticks*.gz'),(R,'Repeat/ticks*.gz')]:
        for r in stream(path,pat):
            if r['frame'] in (68,138) or 8 <= r['frame'] <= 57:
                ticks[r['job'],r['frame']] = r

    def delta(key,ref,k):
        t,u = ticks[key,k], ticks[ref,k]
        a,b = t['pre'],u['pre']
        dx,dy = np.subtract(a['position'],b['position'])[:2]
        s,c = np.sin(b['heading']),np.cos(b['heading'])
        d = a['heading']-b['heading']
        return dict(distance=np.hypot(dx,dy),cross=-s*dx+c*dy,along=c*dx+s*dy,
                    heading=np.arctan2(np.sin(d),np.cos(d)),speed=a['speed']-b['speed'])

    source = []
    cap = pd.read_csv(OLD/'Capture/episodes.csv')
    for seed,g in cap[cap.case=='c080'].groupby('train_seed'):
        ok,fail = g.sort_values('success',ascending=False).job
        for k in range(8,54,5):
            diff = np.array([np.subtract(ticks[ok,i]['action'],ticks[fail,i]['action'])[:2]
                             for i in range(k,k+5)])
            source.append(dict(seed=seed,frame=k,**delta(ok,fail,k),steer=diff[0,0],accel=diff[0,1],
                               steer_mae=abs(diff[:,0]).mean(),accel_mae=abs(diff[:,1]).mean(),
                               target_speed=ticks[ok,k]['control']['target_speed_mps']-
                                            ticks[fail,k]['control']['target_speed_mps']))
    save(source, 'capture_gaps')
    a = []
    for r in z.itertuples():
        for k in ([68,138] if r.case=='c031' else [53]):
            reached = (r.job,k) in ticks
            a.append(dict(case=r.case,train_seed=r.train_seed,action_offset=r.action_offset,frame=k,
                          arm=r.arm,success=r.success,term=r.termination,end=r.terminal_frame,
                          reached=int(reached),**(delta(r.job,REF[r.case],k) if reached else {})))
    g = pd.DataFrame(a)
    save(g,'geometry')
    rows = []
    for (case,seed,offset,k),b in g.groupby(['case','train_seed','action_offset','frame']):
        for subset in (['all','common8'] if case=='c031' else ['all']):
            group = b if subset=='all' else b[b.arm.isin('Z100 ZZ AA BB AZ ZA ZB U'.split())]
            t = group[group.reached.eq(1)]
            p = t[t.success.eq(1)]
            failed = t[t.success.eq(0)]
            events = {'any':failed} if case=='c031' else {
                'contact':failed[failed.term.str.startswith('contact')],
                'off':failed[failed.term.eq('off_drivable')]}
            for event,f in events.items():
                for metric in ['cross','distance','speed','along']:
                    d = p[metric].to_numpy()[:,None]-f[metric].to_numpy()
                    rows.append(dict(case=case,seed=seed,offset=offset,frame=k,subset=subset,
                                     against=event,metric=metric,not_reached=len(group)-len(t),
                                     passing=len(p),failing=len(f),pairs=d.size,
                                     lower=(d<0).sum(),tied=(d==0).sum(),higher=(d>0).sum()))
    save(rows,'rank')


def probes(z):
    heads = z[['group','train_seed','head','arm']].drop_duplicates()
    vectors = defaultdict(dict)
    for root,pattern in [(C/'p789/results/P9','fm4*.gz'),(EARLY,'P*/fm4*.gz'),
                         (OLD,'P*/fm4*.gz'),(R,'P*/fm4*.gz')]:
        for r in stream(root,pattern):
            if r['head'].startswith('p9_'):
                continue
            ctrl = np.array(r['cmd'])
            w = np.r_[1,r['valid'],r['valid']] * np.array([.25]+[.1]*5+[.05]*5)
            y = np.r_[r['speed'],ctrl[:,0],ctrl[:,1]] / np.array([.8]+[.085]*5+[.15]*5)
            vectors[r['head']][r['case'],r['frame'],r['seed']] = y*np.sqrt(w/w.sum())

    def matrix(h):
        return np.array([vectors[h][k] for k in sorted(vectors['root'])]).reshape(12,4,4,-1)

    def dist(a,b):
        return np.linalg.norm(a[...,None,:]-b[...,None,:,:],axis=-1).mean(axis=(-2,-1))

    def fm(x,y):
        a,b = matrix(x),matrix(y)
        p = ((a-b)**2).sum(-1).mean(axis=(1,2))
        e = (2*dist(a,b)-dist(a,a)-dist(b,b)).mean(axis=-1)
        return np.array([p.mean(),np.quantile(p,.9),e.mean(),np.quantile(e,.9)])

    rows = []
    for (panel,seed),sub in heads.groupby(['group','train_seed']):
        by_arm = dict(zip(sub.arm,sub['head']))
        base = by_arm['B100' if panel=='D3' else 'Z100']
        dv = {a:fm(h,'root') for a,h in by_arm.items()}
        for arm,h in by_arm.items():
            v = dv[arm]
            m = fm(h,base)
            rows.append(dict(group=panel,seed=seed,arm=arm,paired_mse=v[0],mse90=v[1],energy=v[2],
                energy90=v[3],mse_vs100=m[0],mse90_vs100=m[1],energy_vs100=m[2],energy90_vs100=m[3],
                **{'pct_vs_'+a:max(200*abs(v-u)/(v+u)) for a,u in dv.items()
                   if a in ('Both','Slow','FirstOK','FirstFail','Span','Half','AA','ZZ','ZA','ZB')}))
    save(rows,'fm4')
    values = []
    for folder,pat in [(EARLY,'P*/dense_k260*.gz'),(OLD,'P*/dense*.gz'),(R,'P*/dense*.gz')]:
        for r in stream(folder,pat):
            if r['role']=='repair' and r['branch'] in ('c080-8','c031-6','c152-12','c152-14'):
                values.append((r['head'],r['branch'],r['prob'],r['C']*r['prob'],r['loss']*r['prob']))
    v = pd.DataFrame(values,columns=['head','branch','prob','C','loss']).groupby(['head','branch']).sum()
    save(heads.merge(v[['C','loss']].div(v.prob,axis=0).reset_index()),'dense')


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    rows = outcomes()
    geometry(rows)
    probes(rows)
