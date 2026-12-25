"""Research-side analysis of published P17–18 outcomes. Never imported by the server."""
from pathlib import Path
from collections import defaultdict
import json
import gzip
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent
C = HERE.parent
R = C/'p17_18/results'
OUT = HERE/'observed'


def rows(path, pat):
    for f in sorted(path.glob(pat)):
        with gzip.open(f,'rt') as stream:
            yield from map(json.loads,stream)


def save(df,name):
    df.to_csv(OUT/(name+'.csv'),index=False,float_format='%.9g')


def outcomes():
    t = pd.concat([pd.read_csv(f) for f in R.glob('P*/episodes.csv')],ignore_index=True)
    for key,reason in [('fault','contact_at_fault'),('off','off_drivable'),('other_contact','contact_not_at_fault')]:
        t[key] = (t.termination==reason).astype(int)
    def tab(x,keys):
        return x.groupby(keys).agg(n=('job','size'),success=('success','sum'),
            DS=('DS','mean'),fault=('fault','sum'),off=('off','sum'),
            other_contact=('other_contact','sum')).reset_index()
    save(tab(t,['stage','arm','train_seed','case','purpose']),'per_case')
    w = t[(t.purpose!='keep') & t.stage.str.startswith('P18') & (t.arm!='Z')]
    save(pd.concat([tab(w.assign(scope='all'),['arm','scope']),
                    tab(w.assign(scope=w.purpose),['arm','scope'])]),'methods')
    z=t[(t.group=='D2') & t.arm.isin(['A','B','Z']) & (t.purpose=='peer')]
    save(tab(z,['arm','train_seed']),'D2_peers')
    h=pd.read_csv(C/'p15_16/results/P16b/episodes.csv')
    def rates(x):
        return x[x.case!='c108'].groupby(['head','case']).success.mean()
    save(pd.concat([rates(h).rename('P16b'),rates(t).rename('current')],axis=1,join='inner').reset_index(),'repeat')
    return t


def choices():
    v = pd.DataFrame(rows(R,'P18*/probe_rows-*.gz'))
    w = v.groupby(['head','block','trial','branch','frame'])[['prob','C']].mean()
    w['sum'] = w['prob']*w.C
    z = w.groupby(['head','block','trial','branch'])[['sum','prob']].sum()
    q = (z['sum']/z.prob).to_dict()
    out = []
    for r in rows(R,'P18*/decisions-*.gz'):
        h,k,sel = r['head'],r['block'],r['pick']
        a,b = ('c152-14','c152-12') if 'D2' in h else ('c080-4','c080-8')
        risk = r['risk']
        arms = ('U','A','B')
        loc = r['local']
        Q = lambda trial,x:q[h,k,trial,x]/r['scale'][x]
        worst = lambda trial:max(risk[trial].values())
        local = min(arms,key=loc.get)
        out.append(dict(head=h,block=k,policy=h[-1],group=h[-4:-2],pick=sel,
            local_on_same_state=local,eligible=''.join(r['eligible']),B_eligible=int('B' in r['eligible']),
            min_risk=min(arms,key=worst),binding=max(risk[sel],key=risk[sel].get),
            H_chosen=worst(sel),H_U=worst('U'),H_local=worst(local),
            winner_on_B=min(arms,key=lambda trial:Q(trial,b)),
            **{f'{trial}_value_{lab}':Q(trial,x) for trial in arms for lab,x in [('A',a),('B',b)]},
            min_from_A=sum(Q(trial,a)<Q(trial,b) for trial in arms)))
    save(pd.DataFrame(out).sort_values(['head','block']),'choices')


def history():
    hist=pd.read_csv(C.parent/'results/navsafe.csv')
    rule=pd.read_csv(C.parent/'results/assignments.csv').query("bank=='A'").pivot(index='case',columns='arm',values='candidate')
    ds=hist.pivot(index='case',columns='run',values='ds')
    m=hist.pivot(index='case',columns='run',values='success')
    f=hist.assign(fault=(hist.termination=='contact_at_fault').astype(int)).pivot(index='case',columns='run',values='fault')
    s=pd.read_csv(C.parent/'h2h3/stage1/design/cases.csv').set_index('case').loc[m.index]
    flags={'root_official':m.root==1,'changed':m.index.isin(rule[rule.J!=rule.L].index),
           'unchanged':m.index.isin(rule[rule.J==rule.L].index),
           'uncovered':(m.root==0)&~m.index.isin(rule.index),
           'strict_subset':s.group=='keep','known_four_subset':s.sentinel==1,
           'strict_other_subset':(s.group=='keep') & (s.sentinel==0)}
    out=[]
    for tag,idx in flags.items():
        for i,key in enumerate(['','2','3']):
            a,b='joint'+key,'local'+key
            out.append(dict(stratum=tag,order=i+1,n=idx.sum(),
                DS_contribution=(ds.loc[idx,a]-ds.loc[idx,b]).sum()/280,
                success_J=m.loc[idx,a].sum(),success_L=m.loc[idx,b].sum(),
                fault_J=f.loc[idx,a].sum(),fault_L=f.loc[idx,b].sum()))
    save(pd.DataFrame(out),'historical_JL')


def fm4(t):
    data=defaultdict(dict)
    for p in [C/'p789/results/P9', C/'p13_14/results/P14a', C/'p13_14/results/P14b',
              C/'p15_16/results/P16b', *sorted(R.glob('P1*'))]:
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
    for (stage,seed),g in t.groupby(['stage','train_seed']):
        scores={row.arm:four(row.head) for row in g.drop_duplicates('head').itertuples()}
        for arm,v in scores.items():
            out.append(dict(stage=stage,seed=seed,arm=arm,paired_mse=v[0],mse_p90=v[1],
                   energy_v=v[2],energy_p90=v[3],
                   **{'max_pct_vs_'+a:max(200*abs(v-u)/(v+u)) for a,u in scores.items()}))
    save(pd.DataFrame(out),'fm4')


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    t=outcomes()
    choices()
    history()
    fm4(t)
