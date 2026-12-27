"""Descriptive displacement across the two mandated evaluations of the same checkpoints."""
from jobs import *
from analyze import ORDERS
from paired import estimate

def compare():
    # Reads closed development panels only. Never substitute these results in a gate.
    d=OUT/'S3/analysis'
    panel=read(OUT/'S3/frozen/panel.csv')
    old=read(OUT/'S2/analysis/panel_rows.csv')
    new=read(d/'panel_rows.csv')
    prior={(r['physical'],r['case'],r['order']):r for r in old if r['arm']==r['physical']}
    reused={r['arm']:r['source'].split('/')[1] for r in read(OUT/'S3/frozen/arms.csv') if r['source']!='train'}
    raw=[];summaries=[];paired={}
    for p,src in reused.items():
        joined=[]
        for r in new:
            if r['arm']!=p:continue
            z=prior[src,r['case'],r['order']]
            joined.extend([dict(z,arm='E2'),dict(r,arm='E3')])
            raw.append(dict(case=r['case'],drive=r['drive'],order=r['order'],physical=p,source=r['source'],
                e2_job=z['job'],e3_job=r['job'],score_e2=float(z['score']),score_e3=float(r['score']),
                ds=float(r['score'])-float(z['score']),success=float(r['success'])-float(z['success']),
                strict=float(r['strict'])-float(z['strict']),fault=float(r['fault'])-float(z['fault'])))
        paired[p]=estimate(panel,joined,dict(E3=1,E2=-1),ORDERS)
        for order in ORDERS:
            data=[r for r in raw if r['physical']==p and r['order']==order]
            summaries.append(dict(physical=p,order=order,n=len(data),**paired[p]['orders'][order],
                gain=sum(r['success']>0 for r in data),loss=sum(r['success']<0 for r in data),
                changed_success=sum(r['success']!=0 for r in data),changed_strict=sum(r['strict']!=0 for r in data)))
    savecsv(d/'repeated_head_cases.csv',raw)
    savecsv(d/'repeated_head_orders.csv',summaries)
    write(d/'repeated_head_estimates.json',paired)
    observed=js(d/'contrasts.json')
    retrospective=js(d/'using_E2_for_references.json')
    diffs=[]
    for k,v in observed.items():
        if '_vs_' not in k or not v['distinct']:continue
        a,b=k.split('_vs_')
        if a>=b or 'SIMPLE' in (a,b):continue
        left=v['mean']['ds'];right=retrospective[k]['mean']['ds']
        diffs.append(dict(left=a,right=b,current=left,substituted=right,changed_sign=left*right<0))
    savecsv(d/'substitution.csv',diffs)

if __name__=='__main__':compare()
