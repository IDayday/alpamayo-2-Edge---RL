"""Deterministic training slots and action-noise clocks. No analysis or selection."""
import random
from bisect import bisect_left
from itertools import accumulate
from functools import lru_cache

ALT_OFFSET = 460003


def sampling_seeds(episode,frame):
    f=int(frame)
    switch=episode.get('switch_frame')
    key='suffix_offset' if switch not in ('',None) and f>=int(switch) else 'action_offset'
    return f, f+int(episode[key])


def materialize(job,book,ts,entries,retain):
    # Regenerate the same 260-step draw for every branch, and slice only afterwards.
    seed=int(job['seed'])
    rng=random.Random(seed)
    independent=random.Random(seed+5300000)
    menu=job['branches'].split()
    pool=sorted((ts[r['case']],r['case']) for r in retain)
    cursor=seed-1222244
    rows=[]
    def pick(a,x):
        return a[min(int(x*len(a)),len(a)-1)]

    @lru_cache(None)
    def dist(branch):
        case,index=branch.split('-')
        item=book['samples'][book['groups'][ts[case]][int(index)]]
        before=item['before']
        post=list(entries(item))[len(before):]
        return before,[r for r,_ in post],list(accumulate(float(w) for _,w in post))

    for k in range(1,261):
        positions=[1+(cursor+i)%4 for i in range(5)]+[0,0,0]
        rng.shuffle(positions)
        cursor+=5
        for j,p in enumerate(positions):
            u,v,w=rng.random(),rng.random(),rng.random()
            coin=independent.randrange(2)
            if p:
                branch=menu[p-1]
                before,after,cdf=dist(branch)
                r=pick(before,v) if before and u<.12 else after[bisect_left(cdf,v*cdf[-1])]
            else:
                token,branch=pick(pool,w)
                r=pick(book['keep'][token],v)
            if not int(job['init_step'])<k<=int(job['steps']):
                continue
            key=f"{branch}@{r['f']}"
            pair=int(int(job['paired']) and p>0 and r['role']=='repair')
            rows.append(dict(run=job['run'],k=k,rank=j//4,slot=j%4,role=f'F{p}' if p else 'K',
                position=p,phase=k%10,active=1,is_donor=0,row=key,original_row=key,old_pad=0,
                sample=r['role'],pair=pair,coin=coin,alt_seed=int(r['f'])+ALT_OFFSET if pair else '',
                u=u,v=v,w=w))
    return rows
