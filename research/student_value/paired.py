"""Paired effects on one preregistered, equally weighted panel. No job control."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

def estimate(panel, episodes, contrast, orders, draws=20000):
    """panel: case,drive; episodes: case,arm,order,score,success,strict,fault,status,fallback.
    Each arm in the contrast is a physical arm or an expanded, explicitly labelled alias.
    """
    if (len(orders)<2 or len(set(orders))!=len(orders)
        or not contrast or not all(np.isfinite(v) for v in contrast.values())
        or abs(sum(contrast.values()))>1e-8
        or abs(sum(v for v in contrast.values() if v>0)-1)>1e-8):
        raise ValueError("Expected paired orders and weights for left minus right")
    cases={}
    for r in panel:
        if not r['case'] or not r['drive'] or r['case'] in cases:
            raise ValueError("Missing or nonunique panel key")
        cases[r['case']]=r['drive']
    drives=sorted(set(cases.values()))
    if len(drives)<2:
        raise ValueError("Single-group results are descriptive only")
    data=defaultdict(dict)
    for r in episodes:
        if r['arm'] not in contrast or str(r['order']) not in orders:
            continue
        rows=data[r['arm'],str(r['order'])]
        if r['case'] not in cases or r['case'] in rows or r['status']!='done' or int(r['fallback'])!=0:
            raise ValueError("Unpaired, repeated, missing or fallback episode")
        values=[float(r[k]) for k in ('score','success','strict','fault')]
        if not 0<=values[0]<=100 or any(x not in (0,1) for x in values[1:]) or values[2]>values[1]:
            raise ValueError("Unusable score or event")
        rows[r['case']]=np.array(values)
    paired=[]
    for k in orders:
        if any(data[arm,k].keys()!=cases.keys() for arm in contrast):
            raise ValueError("Incomplete panel: no complete-case dropping")
        paired.append(np.stack([sum(w*data[arm,k][case] for arm,w in contrast.items())
                                for case in sorted(cases)]))
    def summary(arr):
        return dict(ds=float(arr[:,0].mean()),success=float(arr[:,1].sum()),
                    strict=float(arr[:,2].sum()),fault=float(arr[:,3].sum()))
    v=np.mean(paired,axis=0)
    groups=np.array([drives.index(cases[c]) for c in sorted(cases)])
    size=np.bincount(groups)
    sums=np.bincount(groups,weights=v[:,0])
    leave=(sums.sum()-sums)/(size.sum()-size)
    rng=np.random.default_rng(241223)
    sample=[]
    for first in range(0,draws,256):
        idx=rng.integers(0,len(drives),size=(min(256,draws-first),len(drives)))
        sample.append(sums[idx].sum(1)/size[idx].sum(1))
    lo,hi=np.quantile(np.concatenate(sample),[.025,.975])
    orders_out={k:summary(x) for k,x in zip(orders,paired)}
    v0=summary(v)
    robust=bool(min(t['ds'] for t in orders_out.values())>0 and lo>0 and leave.min()>0
                and v0['strict']>=-1e-8 and v0['fault']<=1e-8)
    return dict(contrast=contrast,cases=len(cases),drives=len(drives),orders=orders_out,
                mean=v0,interval=[float(lo),float(hi)],delete_one=[float(leave.min()),float(leave.max())],
                robust=robust,lead=bool(robust and v0['ds']>=1.0),
                success_gain=bool(robust and v0['ds']>=1.0 and v0['success']>=3))
def read_rows(p):
    with p.open(newline='',encoding='utf-8-sig') as f:
        yield from csv.DictReader(f)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel",type=Path)
    p.add_argument("episodes",type=Path)
    p.add_argument("weights",type=json.loads)
    p.add_argument("--orders",nargs="+",required=True)
    a=p.parse_args()
    print(json.dumps(estimate(read_rows(a.panel),read_rows(a.episodes),a.weights,a.orders),
                     ensure_ascii=False,indent=2))
