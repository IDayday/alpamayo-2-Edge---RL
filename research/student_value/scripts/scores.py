"""Drive-crossed estimators and frozen replacement rule. No post-fit rollout access."""
from jobs import *
import numpy as np,collections,random,itertools,math
from archive import chunks,origin
from functools import lru_cache
S1=OUT/'S1'
METHODS=['N','SHORT','CTRL','FM','PAD','CUPID','PAD_P','CUPID_P','CENTER','GUARD']
BASES=['PAD','CUPID','PAD_P','CUPID_P','FM','CTRL','SHORT']
def pairpick(score,n):
    return min(range(len(score)),key=lambda i:(-float(score[i]),i!=n,i))
def vec(r,k):return np.asarray(r[k],dtype=np.float64)
def std(v):return float(np.std(v))
def available(a):return a is not None and all(x is not None and np.isfinite(x) for x in a)
def matrix(refs,key):
    X=[];w=[]
    for c,rows,weight in refs:
        for r in rows:
            if key not in r:continue
            X.append(r[key]);w.append(r['prob']*weight)
    if not X:return None,None
    X=np.asarray(X);w=np.asarray(w)
    M=X.T@(X*w[:,None]);trace=float(np.trace(M))
    if not np.isfinite(trace) or trace<=0:return None,None
    return M+.01*trace/512*np.eye(512),X.T@w

def feedback(obs,groups):
    y=np.array([[float(q['score'])/100 for q in v] for v in obs.values()])
    fault=np.array([[-float(q['fault']) for q in v] for v in obs.values()])
    h=np.array([[r['behavior'] for r in v] for v in obs.values()])
    dirs={};cent=(y-y.mean(1,keepdims=True))[:,:,None]*h
    dirs['PAD_P']=((y-y.mean())[:,:,None]*h).mean((0,1))
    dirs['CENTER']=cent.mean((0,1))
    for k in [True,False]:
        sel=np.asarray([groups[c]==k for c in obs])
        if sel.any():dirs['CENTER_'+('K' if k else 'U')]=cent[sel].mean((0,1))
    dirs['CENTER_contact']=((fault-fault.mean(1,keepdims=True))[:,:,None]*h).mean((0,1))
    refs=[(i,v[0]['pad']) for i,v in enumerate(obs.values()) if v[0].get('pad') is not None]
    if len(refs)>1:
        ids,H=zip(*refs);z=y[list(ids)].mean(1)
        dirs['PAD']=np.mean((z-z.mean())[:,None]/(np.std(z)+1e-8)*np.asarray(H),0)
    if all('cupid' in r for v in obs.values() for r in v):
        C=np.array([[r['cupid'] for r in v] for v in obs.values()])
        dirs['CUPID_P']=(y[:,:,None]*C).mean((0,1))
    return {k:v for k,v in dirs.items() if np.isfinite(v).all() and np.linalg.norm(v)>0},len(refs)

class Score:
    def __init__(self,h,exclude=None):
        self.h=h;self.node='PROBE' if h=='A' else 'STUDENTS'
        self.dest=OUT/('S1' if h=='A' else 'S4')/'estimation'
        self.dest.mkdir(parents=True,exist_ok=True)
        self.meta={r['case']:r for r in read(S1/'split/development.csv')}
        self.groups={r['case']:r['success']=='True' for r in read(S1/f'bank/parent_{h}.csv')}
        self.drive={c:r['drive'] for c,r in self.meta.items()}
        def permitted(c):return self.meta[c]['drive']!=exclude and int(self.meta[c]['fold'])!=exclude
        self.cal=collections.defaultdict(list)
        for r in read(self.dest.parent/'calibration/episodes.csv'):
            if not permitted(r['case']):continue
            if r['status']!='done' or int(r['fallback']):raise RuntimeError('non-native calibration')
            path=origin(js(O/'native'/r['job']/'result.json'))
            rec=js(path/'tangents.json')
            rec['norm']={key:float(np.linalg.norm(rec[key])) for key in ('behavior','pad','cupid') if key in rec}
            self.cal[r['case']].append(dict(r,**rec))
        for c,v in self.cal.items():
            v.sort(key=lambda x:int(x['action_offset']))
            if len(v)!=3:raise RuntimeError('missing CAL repetition')
        self.info=[c for c,v in self.cal.items() if len(set(float(r['score']) for r in v))>1 and all(np.linalg.norm(r['behavior'])>0 for r in v)]
        self.support=len(self.info)>=8 and len({self.drive[c] for c in self.info})>=4
        self.menu=collections.defaultdict(list)
        for r in read(S1/'bank/branches.csv'):
            if permitted(r['case']):self.menu[r['case']].append(r)
        self.root=O/'features_out'/h
        self.b={c:[js(self.root/c/(r['candidate']+'.json')) for r in seq] for c,seq in self.menu.items()}
        self.N={c:next(i for i,r in enumerate(self.menu[c]) if r['N']=='1') if h=='A' else
               int(np.argmin([a['distance'] for a in z])) for c,z in self.b.items()}
        self.refs={}
        for r in read(S1/'bank/panel.csv'):
            c=r['case']
            if not permitted(c):continue
            if c in self.b:k=str(self.N[c])
            elif int(r['retained']):k='K'
            else:continue
            self.refs[c]=[js(f) for f in sorted((self.root/c/'rows').glob(k+'_*.json'))]
        self.pred={};self.geoms={};self.offsets={};self.folds=[];self.directions=[]
    def inputs(self,fold,half):
        def include(c):return int(self.meta[c]['fold'])!=fold and (not half or int(self.meta[c]['half'])==half)
        obs={c:v for c,v in self.cal.items() if include(c)}
        sources=[c for c in self.refs if include(c)]
        k0=[c for c in sources if c not in self.b]
        a0=[c for c in sources if c in self.b]
        refs=[(c,self.refs[c],.625/len(a0)) for c in a0]+[(c,self.refs[c],.375/len(k0)) for c in k0]
        G,g0=matrix(refs,'g')
        # The velocity-field proxy has its own metric. Missing a complete block
        # excludes that observation; do not carry over a command gradient.
        cuprefs=[(c,r,w) for c,r,w in refs if all('cup' in row for row in r)]
        counts=collections.Counter(c in self.b for c,r,w in cuprefs)
        if min(counts[True],counts[False])>0:
            C,_=matrix([(c,r,(.625 if c in self.b else .375)/counts[c in self.b]) for c,r,w in cuprefs],'cup')
        else:C=None
        guard=[c for c in k0 if c in obs and self.groups[c] and all('R' in v for v in self.refs[c])]
        R=np.asarray([np.array(v['R'])*math.sqrt(v['prob']/len(guard)) for c in guard for v in self.refs[c]]).reshape(-1,512)
        W=R.T@R
        dirs,pad_n=feedback(obs,self.groups)
        if not self.support:dirs={k:v for k,v in dirs.items() if not k.startswith('CENTER')}
        valid={};directions={}
        for method,u in dirs.items():
            basis=C if method=='CUPID_P' else G
            if basis is None:continue
            directions[method]=np.linalg.solve(basis,u)
            self.directions.append(dict(fold=fold,half=half,method=method,u=u.tolist(),x=directions[method].tolist()))
        self.folds.append(dict(fold=fold,half=half,cal=len(obs),references=pad_n,informative=len(set(self.info)&set(obs)),
            cal_K=sum(self.groups[c] for c in obs),n_ref=len(a0),retain=len(k0),cup_n=counts[True],cup_keep=counts[False],
            guard_cases=len(guard),trace_G=float(np.trace(G)) if G is not None else None,trace_W=float(np.trace(W)),
            cal_cases=' '.join(sorted(obs))))
        validW=G is not None and len(guard)>0 and np.trace(W)>0
        if validW and not half:self.geoms[fold]=(G,g0,W)
        for c,b in self.b.items():
            if int(self.meta[c]['fold'])!=fold:continue
            n=self.N[c];X=np.array([r['gradient'] for r in b])
            val=dict(N=[-r['distance'] for r in b],SHORT=[-r['actions'] for r in b],
                CTRL=[-r['ctrl'] for r in b],FM=[-float(np.mean(r['fm'][half-1::2] if half else r['fm'])) if r['fm'] else None for r in b])
            for method,x in directions.items():
                if method=='CUPID_P':val[method]=[float(vec(r,'cupid')@x) if r.get('cupid') else None for r in b]
                else:val[method]=(X@x).tolist()
            if validW and 'CENTER' in val:
                v=np.linalg.solve(G,(g0[None,:]+(.625/46)*(X-X[n])).T)
                penalty=np.sum(v*(W@v),axis=0)
                self.offsets[half,c]=penalty.tolist()
                val['GUARD']=val['CENTER'].copy()
            self.pred[half,c]=val
    def setting(self,method,half):
        choices={};proposed=[]
        for c,b in self.b.items():
            n=self.N[c];s=self.pred[half,c].get(method)
            if not available(s):continue
            if method=='N':top=n
            elif method=='GUARD':
                p=self.offsets[half,c]
                top=pairpick([x if i==n or p[i]<=p[n] else -np.inf for i,x in enumerate(s)],n)
            else:top=pairpick(s,n)
            choices[c]=top
            if len(b)>2 and top!=n and s[top]>s[n] and std(s)>0:
                proposed.append((-(s[top]-s[n])/std(s),c,top))
        alloc=self.N.copy();bydrive=collections.Counter()
        if method=='GUARD':
            _,center=self.setting('CENTER',half)
            for c,t in center.items():
                if t!=self.N[c] and c in choices:alloc[c]=choices[c]
        else:
            for gain,c,t in sorted(proposed):
                d=self.drive[c]
                if bydrive[d]>=2:continue
                if sum(bydrive.values())>=12:break
                bydrive[d]+=1;alloc[c]=t
        return choices,alloc
    def stable(self,m):
        top,alloc=self.setting(m,0)
        h1,_=self.setting(m,1);h2,_=self.setting(m,2)
        together=[c for c in h1.keys()&h2.keys() if len(self.b[c])>1]
        agreement=float(np.mean([h1[c]==h2[c] for c in together])) if together else None
        changed=[c for c,t in alloc.items() if t!=self.N[c]]
        drives={self.drive[c] for c in changed}
        many=[c for c in top if len(self.b[c])>1]
        corr=[]
        for c in top:
            s=self.pred[0,c][m]
            if len(s)<2 or std(s)==0:continue
            for v,n in zip(s,self.b[c]):corr.append(((v-np.mean(s))/std(s),n['distance'],n['actions'],c))
        def association(k):
            if not corr:return None
            z=[]
            for c in top:
                vals=[r for r in corr if r[-1]==c]
                if vals and std([r[k] for r in vals])>0:
                    z.append(float(np.corrcoef([r[0] for r in vals],[r[k] for r in vals])[0,1]))
            return float(np.mean(z)) if z else None
        valid=len(changed)>=6 and len(drives)>=4 and agreement is not None and agreement>=.5
        return alloc,dict(method=m,scorable=len(top),coverage=len(top)/46,fallback=1-len(top)/46,
            halves_common=len(together),agreement=agreement,stable=agreement is not None and agreement>=.5,
            scorable_multiple=len(many),raw_change=sum(top[c]!=self.N[c] for c in many),
            raw_change_rate=sum(top[c]!=self.N[c] for c in many)/len(many) if many else None,
            effective_N_rate=1-len(changed)/len(self.b),
            distance_corr=association(1),length_corr=association(2),replaced=len(changed),drives=len(drives),base_eligible=valid)
    def run(self):
        start=time.time()
        for fold in range(5):
            for half in range(3):self.inputs(fold,half)
        shared=time.time()-start
        savecsv(self.dest/'calibration_sets.csv',self.folds)
        savecsv(self.dest/'feature_cost.csv',(js(p) for p in sorted(self.root.glob('*/complete.json'))))
        chunks(self.dest/'raw','directions',self.directions)
        chunks(self.dest/'raw','cal',(
            {k:r[k] for k in ('job','case','drive','action_offset','score','n','behavior','cupid','pad','norm','elapsed','projection_merge') if k in r}
            for xs in self.cal.values() for r in xs))
        chunks(self.dest/'raw','tangents',(js(p) for p in sorted(self.root.glob('*/rows/*.json'))))
        rows=[];est=[];assign={};top={};stats={};half_top={}
        costs=[]
        for m in METHODS:
            tick=time.monotonic()
            assign[m],z=self.stable(m)
            top[m]=self.setting(m,0)[0]
            half_top[m]=[self.setting(m,k)[0] for k in (1,2)]
            stats[m]=z
            cal=m in ['PAD','CUPID_P','PAD_P','CENTER','GUARD']
            costs.append(dict(method=m,parent=self.h,available=z['scorable']>0,calibration_node=self.node if cal else '',
                shared_rollouts=sum(map(len,self.cal.values())) if cal else 0,extra_rollouts=0,
                shared_geometry_and_scoring_seconds=shared,selection_seconds=time.monotonic()-tick,
                cached_features='feature_cost.csv',device_occupancy='resources.csv'))
        savecsv(self.dest/'cost.csv',costs)
        # Stability threshold applies to calibration methods and noisy FM.
        def eligible(m):
            return stats[m]['stable'] and stats[m]['replaced']>0
        base=next((m for m in BASES if stats[m]['base_eligible']),None)
        simple=next((m for m in ['FM','CTRL','SHORT'] if eligible(m)),None)
        ref=next((m for m in ['CUPID','CUPID_P','PAD'] if eligible(m) and m!=base and
                  (not base or assign[m]!=assign[base])),None)
        for c,b in self.b.items():
            n=self.N[c]
            for i,r in enumerate(b):
                row=dict(parent=self.h,case=c,drive=self.drive[c],candidate=i,N=n,d=r['distance'],length=r['actions'],
                         start=self.menu[c][i]['start'],teacher_frames=self.menu[c][i]['frames'])
                for half in (0,1,2):
                    for m,v in self.pred[half,c].items():
                        key=m+('' if half==0 else f'_half{half}')
                        row[key]=v[i]
                        if v[i] is not None and v[n] is not None:row[key+'_rel']=v[i]-v[n]
                    if (half,c) in self.offsets:row[f'guard_offset_{half}']=self.offsets[half,c][i]
                rows.append(row)
            for m in METHODS:
                t=assign[m][c]
                reason='N' if m=='N' else ('not identifiable' if c not in top[m] else
                    ('full menu optimum N' if top[m][c]==n else ('replaced' if t!=n else 'policy constraints')))
                if m=='GUARD' and assign['CENTER'][c]!=n and t==n:reason='offset guard'
                est.append(dict(case=c,drive=self.drive[c],method=m,N=n,top=top[m].get(c),candidate=t,
                        half1=half_top[m][0].get(c),half2=half_top[m][1].get(c),reason=reason))
        for r in rows:
            for k in METHODS:
                r.setdefault(k,None);r.setdefault(k+'_rel',None)
        savecsv(self.dest/'scores.csv',rows);savecsv(self.dest/'selection.csv',est)
        savecsv(self.dest/'stability.csv',stats.values())
        savecsv(self.dest/'overlap.csv',(
            dict(left=m,right=p,same=sum(assign[m][c]==assign[p][c] for c in self.b),
            both_changed=sum(assign[m][c]!=self.N[c] and assign[p][c]!=self.N[c] for c in self.b),
            same_non_N=sum(assign[m][c]==assign[p][c]!=self.N[c] for c in self.b))
            for m,p in itertools.combinations(METHODS,2)))
        guard_cost=[]
        for f,(G,g,W) in self.geoms.items():
            # Held-out geometry only. All 46 interventions have identical opportunity weight.
            for m in ['N','CENTER','GUARD']:
                delta=sum(vec(self.b[c][t],'gradient')-vec(self.b[c][self.N[c]],'gradient') for c,t in assign[m].items())
                v=np.linalg.solve(G,g+.625/46*delta)
                guard_cost.append(dict(fold=f,method=m,predicted_squared_shift=float(v@W@v)))
        savecsv(self.dest/'guard_prediction.csv',guard_cost)
        rngs={};match=[]
        if base and self.h=='A':
            for name,seed in [('RAND1',715351),('RAND2',715352)]:
                rng=random.Random(seed);alloc=self.N.copy()
                for c in sorted(self.N):
                    t=assign[base][c];b=self.b[c]
                    if t==self.N[c]:continue
                    def gap(i):return (abs(b[i]['actions']-b[t]['actions']),
                        abs(int(self.menu[c][i]['start'])-int(self.menu[c][t]['start'])),
                        abs(b[i]['distance']-b[t]['distance']),i)
                    options=sorted((i for i in range(len(b)) if i!=self.N[c]),key=gap)[:4]
                    u=rng.choice(options);alloc[c]=u
                    match.append(dict(arm=name,seed=seed,case=c,drive=self.drive[c],base=t,
                        pool=' '.join(map(str,options)),pick=u,same=int(t==u),decision_gap=gap(u)[0],
                        start_gap=gap(u)[1],distance_gap=gap(u)[2]))
                rngs[name]=alloc
            savecsv(self.dest/'random_matches.csv',match)
        changed=[c for c,n in self.N.items() if assign['CENTER'][c]!=n]
        z=dict(parent=self.h,N=self.N,assign=assign,BASE=base,SIMPLE=simple,REF=ref,stats=stats,
            random=rngs,information_cases=self.info,information_drives=sorted(set(self.drive[c] for c in self.info)),
            center_signal=self.support,guard_reversions=sum(assign['GUARD'][c]==self.N[c] for c in changed),
            guard_opportunities=len(changed),seconds=time.time()-start)
        write(self.dest/'estimators.json',z)
        return z
if __name__=='__main__':Score(sys.argv[1]).run()
