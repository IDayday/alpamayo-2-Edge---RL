"""Fixed continuation schedules and training-only capture gates. No evaluation reads.

materialize returns only k=101..260. train.py must index by k-101, even on resume.
For shifted samples obtain name, ctx, features and coefficients from the new row key.
"""
import csv
import gzip
import random
from functools import lru_cache
from pathlib import Path
from bisect import bisect_left
from itertools import accumulate

BASE=Path(__file__).resolve().parent.parent/'p19_20/results'


@lru_cache(None)
def stream(stage,run):
    with gzip.open(BASE/stage/'slots.csv.gz','rt',newline='') as f:
        rows=[s for s in csv.DictReader(f) if s['run']==run and int(s['k'])>100]
    return sorted(rows,key=lambda s:tuple(int(s[k]) for k in ('k','rank','slot')))


def anchor(capture,trials):
    """trials are the two *training* captures with valid 5-tick decision frames.
    Supply numeric success,goal,contacts,fallback,rep and fields status,job,valid_frames.
    Call only after both jobs have reached a scored terminal state without technical errors.
    """
    clock=list(map(int,capture['clock'].split()))
    for z in sorted(trials,key=lambda r:int(r['rep'])):
        if not (int(z['success'])==1 and int(z['goal'])==1
                and int(z['contacts'])==0 and int(z['fallback'])==0):
            continue
        live=sorted({int(k) for k in z['valid_frames'] if int(k)>=8 and (int(k)-8)%5==0})
        if not set(clock).issubset(live):
            continue
        span=[live[round(i*(len(live)-1)/9)] for i in range(10)]
        return dict(job=z['job'],window=clock,span=span)
    return None


def indices(n,mass,seed):
    """One systematic draw per 20 exposures, shuffled with a common permutation."""
    cdf=list(accumulate(mass))
    for i in range(0,n,20):
        size=min(20,n-i)
        r=random.Random(seed*10000+i)
        u=r.random()
        order=list(range(size))
        r.shuffle(order)
        for j in order:
            yield min(len(cdf)-1,bisect_left(cdf,(j+u)*cdf[-1]/size))


def materialize(job,probs=None,selection=None):
    """probs: original repair row -> unnormalized prob for c152-12 or c080-8.
    selection: an anchor() result, or None if neither training capture qualified.
    A technical error is a blocked run, not a failed admission.
    """
    seq=[]
    for s in stream(job['slot_stage'],job['template']):
        seq.append(dict(run=job['run'],k=int(s['k']),rank=int(s['rank']),slot=int(s['slot']),
                role=s['role'],position=int(s['position']),is_donor=int(s['is_donor']),
                phase=int(s['phase']),active=int(s['active']),row=s['row'],
                original_row=s['row'],original_role=s['sample_role'],old_pad=int(s['pad_length'])))
    rule=job['rule']
    if rule in ('window','span') and selection is None:
        rule='stop'
    seed=int(job['seed'])+(0 if job['group']=='D2' else 100)
    changed=[]
    for s in seq:
        donor=bool(s['is_donor'])
        keep=s['position']==0
        repair=s['original_role']=='repair'
        protected=repair and s['row'].split('-')[0]==job['protect']
        if rule in ('donor_off','peers') and donor:
            s['active']=0
        elif rule=='self' and not (donor or keep):
            s['active']=0
        elif rule=='keep' and not keep:
            s['active']=0
        elif rule=='stop' and protected:
            s['active']=0
        elif rule in ('quota','flat') and donor and repair:
            changed.append(s)
        elif rule in ('window','span') and protected:
            changed.append(s)
    if rule in ('quota','flat'):
        keys=sorted(probs,key=lambda z:int(z.split('@')[1]))
        mass=[float(probs[k]) if rule=='quota' else 1. for k in keys]
    elif rule in ('window','span'):
        keys=[f"live_{job['capture_id']}@{f}" for f in selection[rule]]
        mass=[1.]*len(keys)
    else:
        return seq
    for s,i in zip(changed,indices(len(changed),mass,seed)):
        s['row']=keys[i]
    return seq
