"""Matched estimates on registered panels. No complete-case filtering or seed selection."""
from jobs import *
import math,itertools,collections,numpy as np
from paired import estimate
from freeze import score
S1=OUT/'S1'
ORDERS=['1222251','1222252']
def number(x):
    try:return float(x)
    except (TypeError,ValueError):return None
def enhanced(r):
    v=dict(r)
    for key in ('score','route','comfort','contacts','strict','success','fault','goal'):v[key]=number(v[key])
    v.update(offroad=int(v['termination']=='off_drivable'),contact=int(v['contacts']>0),
         nonfault=int(v['contacts']>0 and not v['fault']),nonfault_contacts=max(0,v['contacts']-v['fault']))
    return v
def stat(rows):
    sums={k:sum(r[k] for r in rows) for k in ('success','strict','goal','fault','offroad','contact','contacts','nonfault','nonfault_contacts')}
    means={}
    for k in ('score','route','comfort'):
        data=[r[k] for r in rows if r[k] is not None]
        means[k]=float(np.mean(data)) if data else None
        means[k+'_observed']=len(data)
    return dict(n=len(rows),**sums,**means,**{k:sum(r[k] for r in rows) for k in ('K','U','repair','lost','held','unrepaired','strict_repair','strict_lost')})
def support(z):
    q=z['mean']
    safety=q['strict']>=-1e-8 and q['fault']<=1e-8
    signs=all(v['ds']>0 for v in z['orders'].values())
    gates=dict(delta_at_least_1=q['ds']>=1,orders_positive=signs,bootstrap_positive=z['interval'][0]>0,
        delete_positive=z['delete_one'][0]>0,strict_not_lower=q['strict']>=-1e-8,fault_not_higher=q['fault']<=1e-8)
    z.update(direction=bool(signs and safety),threshold_05=bool(z['robust'] and q['ds']>=.5),
             threshold_15=bool(z['robust'] and q['ds']>=1.5),gates=gates,
             consistently_reversed=any(all(v[k]*s<0 for v in z['orders'].values()) for k,s in [('ds',1),('strict',1),('fault',-1)]))
    return z
def pairgroups(c,lookup,groups):
    out=[]
    for s,cs in groups.items():
        allorders=[]
        for order in ORDERS:
            dr={a:[lookup[a,order,x] for x in cs] for a in c}
            vals={k:sum(c[a]*sum(r[k] for r in rows) for a,rows in dr.items()) for k in
                 ('score','success','strict','fault','repair','lost','held','unrepaired','contacts','nonfault','offroad','strict_repair','strict_lost')}
            vals['contribution']=vals['score']/len(groups['all'])
            vals['score']=vals['score']/len(cs)
            out.append(dict(stratum=s,n=len(cs),order=order,**vals));allorders.append(vals)
        out.append(dict(stratum=s,n=len(cs),order='mean',**{k:float(np.mean([v[k] for v in allorders])) for k in allorders[0]}))
    return out
def intervention_sets(s,d):
    # These sets depend only on the frozen assignments. Keep the predeclared
    # BASE replacement stratum and show disjoint menu contrasts separately.
    arms=js(d/'recipes.json');sets={}
    for arm,config in arms.items():
        if config['dynamic']=='AMOUNT':sets['reallocated_'+arm]=set(config['changed'])
        elif config['dynamic']=='MIX':sets['mix_menu']=set(config['assignment'])
        else:
            nearest=score(config['parent'])['N']
            sets['changed_'+arm]={c for c,i in config['assignment'].items() if i!=nearest[c]}
    for x,y in itertools.combinations(arms,2):
        a,b=arms[x],arms[y]
        if a['parent']!=b['parent'] or a['dynamic']!='fixed' or b['dynamic']!='fixed':continue
        sets[x+'_different_'+y]={c for c,t in a['assignment'].items() if b['assignment'][c]!=t}
    if s==4:
        # Descriptive only: distinguish menu fallback from a score-driven
        # difference. Both are part of the same full-arm intervention.
        for r in crossover_sources():
            if r['different']:
                sets.setdefault('cross_'+r['source'],set()).add(r['case'])
    return {k:v for k,v in sets.items() if v}

def crossover_sources():
    directory=OUT/'S4'
    method=js(directory/'frozen/design.json')['conditions']['method']
    a,b=[{r['case']:r for r in read(OUT/w/'estimation/selection.csv') if r['method']==method} for w in ('S1','S4')]
    output=[]
    for c in read(directory/'crossover.csv'):
        k=c['case'];x,y=a[k],b[k]
        missing=[r['reason']=='not identifiable' for r in (x,y)]
        output.append(dict(c,different=c['different']=='True',reason_A=x['reason'],reason_B=y['reason'],
             top_A=x['top'],top_B=y['top'],source='both_fallback' if all(missing) else 'one_fallback' if any(missing) else 'scored'))
    return output
def changes(s,plan):
    if s in (2,3):return set(js(OUT/'S2/frozen/design.json')['conditions']['affected'])
    return set(plan['conditions'].get('affected',[]))
def panel(s,raw):
    root=OUT/f'S{s}';d=root/'frozen';a=root/'analysis';a.mkdir(exist_ok=True)
    aliases={r['logical']:r['physical'] for r in read(d/'aliases.csv')}
    design=js(d/'design.json');physical=read(d/'arms.csv')
    if s==3 and not raw:
        previous=read(OUT/'S2/native/episodes.csv');raw=[]
        for m in physical:
            source=m['source'].split('/')[1]
            raw.extend(dict(r,arm=m['arm'],reused='E2') for r in previous if r['arm']==source)
        savecsv(root/'native/episodes.csv',raw)
    baseline={h:{r['case']:r for r in read(S1/f'bank/parent_{h}.csv')} for h in 'AB'}
    panel=read(d/'panel.csv');meta={p['case']:p for p in read(S1/'bank/panel.csv')}
    affected=changes(s,design)
    selected=intervention_sets(s,d)
    savecsv(a/'interventions.csv',[dict(stratum=n,case=c) for n,cases0 in selected.items() for c in sorted(cases0)])
    groups=collections.defaultdict(list)
    for p in panel:
        c=p['case'];k=int(meta[c]['K'])
        strata=['all','K' if k else 'U','demonstration' if int(meta[c]['bank']) else 'no_demo',
             'affected' if c in affected else 'unaffected']
        if not k and not int(meta[c]['bank']):strata.append('U_no_demo')
        strata.append('strict_K' if int(meta[c]['K_strict']) else 'strict_U')
        strata.extend(n for n,x in selected.items() if c in x)
        if s==4:
            if not k and baseline['B'][c]['success']=='False':strata.append('both_U')
            strata.append('B_K' if baseline['B'][c]['success']=='True' else 'B_U')
        for role in strata:groups[role].append(c)
    rows=[]
    for r in raw:
        v=enhanced(r);p=baseline[v['parent']][v['case']]
        k=int(p['success']=='True')
        ks=int(k and p['reason']=='goal_reached' and not int(p['contacts']))
        v.update(K=k,U=1-k,repair=(1-k)*v['success'],lost=k*(1-v['success']),
            held=k*v['success'],unrepaired=(1-k)*(1-v['success']),
            strict_repair=(1-ks)*v['strict'],strict_lost=ks*(1-v['strict']))
        for logical,owner in aliases.items():
            if owner==r['arm']:rows.append(dict(v,physical=owner,arm=logical,order=str(v['order'])))
    savecsv(a/'panel_rows.csv',rows)
    lookup={(r['arm'],r['order'],r['case']):r for r in rows}
    totals=[];order_mean={}
    for arm in aliases:
        for name,cases0 in groups.items():
            data=[]
            for order in ORDERS:
                z=stat([lookup[arm,order,c] for c in cases0])
                data.append(z);totals.append(dict(arm=arm,order=order,stratum=name,**z))
            avg={k:float(np.mean([r[k] for r in data])) if all(r[k] is not None for r in data) else None for k in data[0]}
            totals.append(dict(arm=arm,order='mean',stratum=name,**avg))
            if name=='all':order_mean[arm]=avg
    savecsv(a/'strata.csv',totals)
    savecsv(a/'terminations.csv',[dict(arm=k[0],order=k[1],reason=k[2],n=v)
        for k,v in collections.Counter((r['arm'],r['order'],r['termination']) for r in rows).items()])
    contrasts={f'{m}_vs_{n}':{m:1,n:-1} for m in aliases for n in aliases if m!=n}
    contrasts.update({k:v for k,v in design['contrasts'].items() if all(i in aliases for i in v)})
    results={};group_rows=[]
    for name,c in contrasts.items():
        eff=collections.defaultdict(float)
        for m,w in c.items():eff[aliases[m]]+=w
        z=support(estimate(panel,rows,c,ORDERS))
        z['distinct']=any(abs(x)>1.e-12 for x in eff.values())
        comp=pairgroups(c,lookup,groups)
        group_rows.extend(dict(contrast=name,**r) for r in comp)
        z['transition']={r['order']:{k:r[k] for k in ('repair','lost','held','unrepaired','strict_repair','strict_lost')} for r in comp if r['stratum']=='all'}
        z['joint_advantage']=bool(z['lead'] and all(z['transition'][o]['repair']>=0 and z['transition'][o]['lost']<=0
            for o in ORDERS) and (z['transition']['mean']['repair']>=3 or z['transition']['mean']['lost']<=-3))
        results[name]=z
    savecsv(a/'paired_strata.csv',group_rows)
    write(a/'contrasts.json',results)
    write(a/'means.json',order_mean)
    if s in (2,3):prediction(s,a,order_mean,lookup)
def prediction(s,a,means,lookup):
    z=score()
    mdata=read(S1/'estimation/scores.csv')
    mapping={r['case']:{} for r in mdata}
    for r in mdata:mapping[r['case']][int(r['candidate'])]=r
    suite={r['logical']:r['physical'] for r in read(OUT/f'S{s}/frozen/aliases.csv')}
    recipes=js(OUT/f'S{s}/frozen/recipes.json')
    best=max(r['score'] for r in means.values())
    savecsv(a/'selection_loss.csv',[dict(arm=k,score=v['score'],within_batch_gap=best-v['score'],
        reference='post-hoc highest observed mean; optimistically biased') for k,v in means.items()])
    out=[];ordpairs=[];percase=[];rankings=[]
    for m,stats in z['stats'].items():
        if not stats['scorable']:continue
        actual={}
        for arm,p in suite.items():
            rec=recipes[p]
            if rec['dynamic']=='AMOUNT':continue
            by={}
            for c,t in rec['assignment'].items():
                xs=[number(r.get(m+'_rel')) for r in mapping[c].values()]
                if any(x is None for x in xs):
                    # A fixed N observation has identically zero replacement, even with no menu contrast.
                    if t==z['N'][c] and rec['dynamic']=='fixed':by[c]=0.
                    continue
                amp=np.std(xs)
                by[c]=float((np.mean(xs) if rec['dynamic']=='MIX' else xs[t])/amp) if amp else 0.
            if len(by)==len(mapping):actual[arm]=by
            out.append(dict(estimator=m,arm=arm,cases=len(by),prediction=float(np.mean(list(by.values()))) if len(by)==len(mapping) else None,
                observed=means[arm]['score'],fallback=z['stats'][m]['fallback']))
        by_order=sorted(actual,key=lambda arm:(-np.mean(list(actual[arm].values())),arm))
        observed=sorted(actual,key=lambda arm:(-means[arm]['score'],arm))
        for arm in actual:
            val=float(np.mean(list(actual[arm].values())))
            rankings.append(dict(estimator=m,arm=arm,physical=suite[arm],predicted=val,observed=means[arm]['score'],
                predicted_rank=1+len({suite[b] for b in by_order if float(np.mean(list(actual[b].values())))>val+1.e-12}),
                observed_rank=1+len({suite[b] for b in observed if means[b]['score']>means[arm]['score']+1.e-12}),
                stable=stats['stable'],score_only=int(m=='GUARD')))
        for x,y in itertools.combinations(actual,2):
            if suite[x]==suite[y]:continue
            if any(next(b for b in suite if suite[b]==suite[q])!=q for q in [x,y]):continue
            pred=float(np.mean([actual[x][c]-actual[y][c] for c in mapping]))
            truth=means[x]['score']-means[y]['score']
            hit=[]
            for c in mapping:
                pp=actual[x][c]-actual[y][c]
                if abs(pp)<1.e-12:continue
                tr=float(np.mean([lookup[x,o,c]['score']-lookup[y,o,c]['score'] for o in ORDERS]))
                hit.append(int(pp*tr>0))
                percase.append(dict(estimator=m,left=x,right=y,case=c,relative=pp,delta_ds=tr,hit=int(pp*tr>0)))
            ordpairs.append(dict(estimator=m,left=x,right=y,predicted_diff=pred,observed_delta=truth,
                sign_correct=int(pred*truth>0) if abs(pred)>1.e-12 else None,case_non_ties=len(hit),case_hits=sum(hit)))
    savecsv(a/'ranks.csv',rankings)
    savecsv(a/'predictions.csv',out);savecsv(a/'prediction_pairs.csv',ordpairs);savecsv(a/'prediction_cases.csv',percase)
    if s==3:
        old=read(OUT/'S2/analysis/panel_rows.csv')
        old_by={(r['physical'],r['order'],r['case']):r for r in old}
        src={r['arm']:r['source'].split('/')[-1] for r in read(OUT/'S3/frozen/arms.csv') if r['source']!='train'}
        substituted=[]
        for (arm,order,c),r in lookup.items():
            if r['physical'] in src:
                r=dict(old_by[src[r['physical']],order,c],arm=arm)
            substituted.append(r)
        scores0={k:support(estimate(read(OUT/'S3/frozen/panel.csv'),substituted,x['contrast'],ORDERS))
            for k,x in js(a/'contrasts.json').items()}
        write(a/'using_E2_for_references.json',scores0)
