"""P19a transfers one source stream only. Other runs draw fresh paired schedules."""
import csv
import gzip
import random
from bisect import bisect_left
from functools import lru_cache
from itertools import accumulate
from pathlib import Path

P17 = Path(__file__).resolve().parent.parent/'p17_18/results/P17b/slots.csv.gz'
BASE = {'D2': ('c267-1','c152-14','c031-6','c051-0'),
        'D3': ('c133-2','c004-6','c012-3','c080-4')}
POS = {'D2':2, 'D3':4}


@lru_cache(None)
def old(seed):
    with gzip.open(P17,'rt',newline='') as f:
        return [r for r in csv.DictReader(f) if r['run']==f'p17b_{seed}_D2_A']


def crossed(job):
    # Map by occurrence before the P17b reordering, preserving the recipient clock.
    def stream(s):
        return sorted((t for t in old(s) if int(t['is_donor'])),
                      key=lambda t:(int(t['source_step']),int(t['rank']),int(t['slot'])))
    seed,other = int(job['seed']),int(job['donor_stream'])
    def key(t):
        return int(t['k']),int(t['rank']),int(t['slot'])
    move={key(a):(i,b) for i,(a,b) in enumerate(zip(stream(seed),stream(other)),1)}
    out=[]
    for t in sorted(old(seed),key=key):
        k,r,j=key(t)
        ix,src=move.get(key(t),(0,t))
        alt=bool(ix) and job['arm']=='XB'
        out.append(dict(run=job['run'],k=k,rank=r,slot=j,role=t['role'],
            position=int(t['position']),is_donor=int(bool(ix)),active=1,
            row=src['row_alt' if alt else 'row'],sample=src['sample_alt' if alt else 'sample'],
            phase=int(t['phase']),source_step=int(t['source_step']),donor_index=ix,
            transferred_step=int(src['source_step']),pad_length=int(t['pad_length'])))
    return out


def at38(book,ts,index):
    # Resolve the canonical expert program by the private A-bank owner string.
    group=book['groups'][ts['c152']]
    program=group[index].split('-',2)[2]
    owner=f"{ts['c152']}-38-{program}"
    if owner not in group:
        raise LookupError(f'No canonical c152 counterpart at frame 38 for candidate {index}')
    return 'c152-'+str(group.index(owner))


def target(job,book,ts):
    if job['arm']=='EA':
        return at38(book,ts,14)
    if job['arm']=='EB':
        return at38(book,ts,12)
    return job['donor']


def panel_names(bank,book,ts):
    if bank=='D3':
        return [*BASE['D3'],'c080-8']
    result=[*BASE['D2'],'c152-12']
    if bank=='D2early':
        for i in (14,12):
            try:
                result.append(at38(book,ts,i))
            except LookupError:
                continue
    return result


def fresh(job,book,ts,entries,retain):
    """Every run with the same seed has identical positions and uniform variates."""
    g=job['group']
    branches=list(BASE[g])
    branches[POS[g]-1]=target(job,book,ts)
    pool=sorted((ts[r['case']],r['case']) for r in retain)
    rng=random.Random(int(job['seed']))
    seq=[]
    cursor=int(job['seed'])-1222244

    @lru_cache(None)
    def dist(name):
        case,idx=name.split('-')
        item=book['samples'][book['groups'][ts[case]][int(idx)]]
        before=item['before']
        after=list(entries(item))[len(before):]
        return before,[a for a,_ in after],list(accumulate(float(v) for _,v in after))

    def pick(array,u):
        return array[min(int(u*len(array)),len(array)-1)]

    for k in range(1,int(job['steps'])+1):
        pos=[1+(cursor+i)%4 for i in range(5)]+[0,0,0]
        cursor+=5
        rng.shuffle(pos)
        for j,p in enumerate(pos):
            u,v,w=rng.random(),rng.random(),rng.random()
            if p==0:
                token,branch=pick(pool,w)
                row=pick(book['keep'][token],v)
            else:
                branch=branches[p-1]
                before,after,cdf=dist(branch)
                if before and u<0.12:
                    row=pick(before,v)
                else:
                    row=after[bisect_left(cdf,v*cdf[-1])]
            active=(p==0 or job['mask']=='all' or
                    (job['mask']=='solo' and p==POS[g]) or
                    (job['mask']=='zero' and p!=POS[g]))
            seq.append(dict(run=job['run'],k=k,rank=j//4,slot=j%4,role='K' if p==0 else f'F{p}',
                position=p,is_donor=int(p==POS[g]),active=int(active),phase=k%10,
                row=f"{branch}@{row['f']}",sample=row['role'],u=u,v=v,w=w))
    return seq


def materialize(job,book,ts,entries,retain):
    if job['rule']=='cross':
        return crossed(job)
    return fresh(job,book,ts,entries,retain)
