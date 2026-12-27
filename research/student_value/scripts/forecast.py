"""Convert frozen branch scores to assignment forecasts without reading endpoint data."""
from jobs import *
from collections import defaultdict
import numpy as np,itertools

def materialize(d,logical):
    inp=OUT/'S1/estimation'
    z=js(inp/'estimators.json')
    table=defaultdict(dict)
    for row in read(inp/'scores.csv'):table[row['case']][int(row['candidate'])]=row
    predictions=[];pairs=[]
    for method in list(z['stats'])+['CENTER_K','CENTER_U','CENTER_contact']:
        if method in z['stats'] and not z['stats'][method]['scorable']:continue
        values={}
        for arm,r in logical.items():
            if r['dynamic']=='AMOUNT':
                predictions.append(dict(estimator=method,arm=arm,cases=0,note='opportunity control, no within-menu forecast'));continue
            relative=[];raw=[];nulls=0
            for case,idx in r['assignment'].items():
                same=idx==z['N'][case] and r['dynamic']=='fixed'
                v=[item.get(method+'_rel','') for item in table[case].values()]
                if not all(v):
                    nulls+=1
                    if same:relative.append(0.);raw.append(0.)
                    continue
                x=np.array(v,dtype=float)
                dv=x[idx] if r['dynamic']=='fixed' else x.mean()
                sigma=float(x.std())
                relative.append(float(dv/sigma) if sigma else 0.)
                raw.append(float(dv))
            ok=len(relative)==len(table)
            val=float(np.mean(relative)) if ok else None
            values[arm]=val
            source='unavailable' if not ok else 'positive' if val>0 else 'negative' if val<0 else 'tie'
            predictions.append(dict(estimator=method,arm=arm,cases=len(relative),missing_menus=nulls,
                changed_or_mixed=sum(r['dynamic']=='MIX' or u!=z['N'][c] for c,u in r['assignment'].items()),
                standardized_vs_N=val,mean_raw_vs_N=float(np.mean(raw)) if ok else None,direction_vs_N=source,
                note='same N contributes zero; MIX uses uniform expectation; no DS scale'))
        for x,y in itertools.combinations(values,2):
            a,b=values[x],values[y]
            delta=a-b if a is not None and b is not None else None
            pairs.append(dict(estimator=method,left=x,right=y,delta=delta,
                direction='not scorable' if delta is None else 'tie' if abs(delta)<1.e-12 else x if delta>0 else y))
    savecsv(d/'estimates.csv',predictions);savecsv(d/'forecast_pairs.csv',pairs)
