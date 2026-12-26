"""P21-P22 research-side calculations. Never used by server dispatch or training."""
from pathlib import Path
from collections import defaultdict
import gzip
import json
import pandas as pd
import numpy as np

HERE=Path(__file__).resolve().parent
C=HERE.parent
R=C/'p21_22/results'
OLD=C/'p19_20/results'
OUT=HERE/'observed'


def save(df,key):
    df.to_csv(OUT/(key+'.csv'),index=False,float_format='%.9g')


def records(d,pat):
    for f in sorted(d.glob(pat)):
        with gzip.open(f,'rt') as stream:
            yield from map(json.loads,stream)


def table(t,keys):
    return t.groupby(keys).agg(n=('job','size'),ref=('ref','sum'),success=('success','sum'),
        strict=('strict','sum'),DS=('DS','mean'),route=('route','mean'),fault=('fault','sum'),
        off=('off','sum'),other=('other','sum'),end=('terminal_frame','mean')).reset_index()


def outcomes():
    x=pd.concat([pd.read_csv(R/p/'episodes.csv') for p in
                 ['Capture','Early','Endpoint','Repeat','Swap']],ignore_index=True)
    for k,z in [('fault','contact_at_fault'),('off','off_drivable'),('other','contact_not_at_fault')]:
        x[k]=x.termination.eq(z).astype(int)
    x['strict']=(x.success.eq(1)&x.goal.eq(1)&x.contacts.eq(0)).astype(int)
    x['ref']=x.status.eq('referenced').astype(int)
    cols=['stage','group','arm','case']
    save(table(x,cols+['train_seed']),'per_case')
    save(table(x,cols),'total')
    q=x[(x.stage=='Endpoint') & (x.purpose=='primary')]
    out=[]
    for (g,seed),t in q.groupby(['group','train_seed']):
        contrasts=([('BB','BZ','ZB','ZZ'),('AA','AZ','ZA','ZZ')] if g=='D2'
                   else [('Both','Self','Peers','K')])
        for a,b,c,d in contrasts:
            for key in ['success','DS']:
                v=t.groupby('arm')[key].mean()
                out.append(dict(group=g,seed=seed,arms='/'.join([a,b,c,d]),outcome=key,
                    a=v[a],b=v[b],c=v[c],d=v[d],a_minus_b=v[a]-v[b],a_minus_c=v[a]-v[c],
                    interaction=v[a]-v[b]-v[c]+v[d]))
    save(pd.DataFrame(out),'effects')
    return x


def tracks(x):
    pos={(z['job'],z['frame']):np.array([*z['pre']['position'][:2],z['pre']['heading'],z['speed']])
         for z in records(R,'*/ticks-*.gz')}
    gates={g['capture_id']:g['selection']['job'] for g in records(R,'Capture/gates*.gz') if g['gate']}
    out=[]
    for e in x[(x.purpose=='primary')&(x.ref==0)].itertuples():
        # Fixed cross-order reference only for the c031 within-case geometry diagnostic.
        ref=gates['D2_1222245' if e.group=='D2' else 'D3_'+str(e.train_seed)]
        for k in ([33,53,68,93,128,133,138,173] if e.group=='D2' else [33,43,53,63,83,113,133,153,163]):
            if (e.job,k) not in pos:
                continue
            z=pos[e.job,k]
            u=pos[ref,k]
            dx,dy=z[:2]-u[:2]
            ch,sh=np.cos(u[2]),np.sin(u[2])
            out.append(dict(case=e.case,seed=e.train_seed,arm=e.arm,rep=e.rep,success=e.success,
                reference=ref,frame=k,distance=np.hypot(dx,dy),cross=-dx*sh+dy*ch,
                along=dx*ch+dy*sh,delta_heading=np.arctan2(np.sin(z[2]-u[2]),np.cos(z[2]-u[2])),
                delta_speed=z[3]-u[3]))
    a=pd.DataFrame(out)
    save(a,'trajectory')
    rank=[]
    for (s,k),t in a[a.case=='c031'].groupby(['seed','frame']):
        v=t.groupby('arm')[['success','distance','cross']].mean()
        for key in ['distance','cross']:
            p=v.loc[v.success==1,key].to_numpy()
            n=v.loc[v.success==0,key].to_numpy()
            rank.append(dict(seed=s,frame=k,key=key,passing=len(p),failing=len(n),
                             lower_in_passing=(p[:,None]<n).sum(),pairs=len(p)*len(n)))
    save(pd.DataFrame(rank),'within_case')


def diagnostics(x):
    slots=pd.concat([pd.read_csv(p) for p in sorted(R.glob('P*/slots.csv.gz'))])
    sel=slots[slots.row.str.startswith(('live_','c031-','c080-','c152-'))]
    save(sel.groupby(['run','row','active','sample_role']).size().reset_index(name='n'),'exposure')
    hs=x[(x.purpose=='primary')&(x.ref==0)][['head','arm','train_seed','group']].drop_duplicates()
    terms=[]
    for directory,pat in [(R,'P*/dense-*.gz'),(OLD,'P*/dense_k260-*.gz')]:
        for r in records(directory,pat):
            if r['role']=='repair' and r['branch'] in ('c031-6','c080-8','c152-12','c152-14'):
                terms.append((r['head'],r['branch'],r['prob'],r['prob']*r['C'],r['prob']*r['loss']))
    v=pd.DataFrame(terms,columns=['head','branch','prob','C','loss']).groupby(['head','branch']).sum()
    save(hs.merge(v[['C','loss']].div(v.prob,axis=0).reset_index()),'dense')
    data=defaultdict(dict)
    for path,pat in [(C/'p789/results/P9','fm4*.gz'),(OLD,'P*/fm4*.gz'),(R,'P*/fm4*.gz')]:
        for z in records(path,pat):
            if z['head'].startswith('p9_'):
                continue
            v=np.array(z['cmd'])
            m=np.r_[1,z['valid'],z['valid']]
            sc=np.array([0.8]+[.085]*5+[.15]*5)
            wt=np.array([.25]+[.1]*5+[.05]*5)*m
            data[z['head']][z['case'],z['frame'],z['seed']]=np.r_[z['speed'],v[:,0],v[:,1]]/sc*np.sqrt(wt/wt.sum())
    def mat(h):
        return np.array([data[h][k] for k in sorted(data['root'])]).reshape(12,4,4,-1)
    def dist(a,b):
        return np.linalg.norm(a[...,None,:]-b[...,None,:,:],axis=-1).mean(axis=(-2,-1))
    def four(h,ref):
        a,b=mat(h),mat(ref)
        p=((a-b)**2).sum(-1).mean(axis=(1,2))
        e=(2*dist(a,b)-dist(a,a)-dist(b,b)).mean(axis=-1)
        return np.array([p.mean(),np.quantile(p,.9),e.mean(),np.quantile(e,.9)])
    out=[]
    for (g,s),t in hs.groupby(['group','train_seed']):
        k100=f'p20b_{s}_D3_B_k100' if g=='D3' else f'p19b_{s}_D2_Z_k100'
        d={z.arm:four(z.head,'root') for z in t.itertuples()}
        for r in t.itertuples():
            v=d[r.arm]
            out.append(dict(group=g,seed=s,arm=r.arm,paired_mse=v[0],mse_p90=v[1],energy=v[2],
                   energy_p90=v[3],mse_vs_reference100=four(r.head,k100)[0],
                   **{'pct_vs_'+a:max(200*abs(v-u)/(v+u)) for a,u in d.items()
                      if a in ['Span','Window','Stop','Peers','ZA','ZB','Both','U']}))
    save(pd.DataFrame(out),'fm4')


def history():
    h=pd.read_csv(C.parent/'results/navsafe.csv')
    s=h.pivot(index='case',columns='run',values='success')
    out=[]
    for i in (0,1):
        for j in (0,1):
            ix=(s.root==i)&(s.joint==j)
            for a in ['j_plain','j_adapt','j_clip','j_protected','j_protected_rep','j_protected2','j_protected3']:
                out.append(dict(root=i,joint=j,next_run=a,n=ix.sum(),success=s.loc[ix,a].sum(),
                                lost=' '.join(s.index[ix&s[a].eq(0)]) if j else ''))
    save(pd.DataFrame(out),'history')


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    x=outcomes()
    tracks(x)
    diagnostics(x)
    history()
