"""P26 continuations, using only the P24 Both slot order and P21 training Captures."""
from pathlib import Path
from functools import lru_cache
import csv
import gzip
import random

HERE = Path(__file__).resolve().parent
P24 = HERE.parent/'p23_24/results/P24/slots.csv.gz'
FRAMES = tuple(range(8,54,5))
ORIGINS = (1222244,1222245)


@lru_cache(None)
def stream(template):
    with gzip.open(P24, 'rt', newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['run']==template]
    return sorted(rows,key=lambda r: tuple(int(r[k]) for k in ('k','rank','slot')))


def pool(seed):
    """Matched source student and time for all three pools. 20 rows per block."""
    for b in range(10):
        keys = [(origin,f) for origin in ORIGINS for f in FRAMES]
        random.Random(83000000 + seed*10 + b).shuffle(keys)
        for origin,f in keys:
            prefix = f'live_D3_{origin}_'
            good = prefix + f'ok@{f}'
            bad = prefix + f'fail@{f}'
            # Alternate within each (student,time), five of each outcome per cell.
            # The chronological capture index, not its outcome, defines unfiltered replay.
            rep = 1 + (b+ORIGINS.index(origin)+FRAMES.index(f))%2
            first_good = (origin==1222245)
            any_row = good if (rep==1)==first_good else bad
            yield dict(origin=origin,frame=f,block20=b+1,unfiltered_rep=rep,
                       PoolOK=good,PoolFail=bad,PoolAll=any_row)


def materialize(job, *unused, **kwargs):
    """Use (k-101)*8 + 4*rank in the worker. Reload data from final row keys."""
    seq = []
    for s in stream(job['template']):
        r = {k:int(s[k]) for k in ('k','rank','slot','position','is_donor','phase','active')}
        r.update(run=job['run'],role=s['role'],row=s['row'],original_row=s['row'],
                 original_role=s['sample_role'],old_pad=int(s['pad_length']))
        seq.append(r)
    own = [r for r in seq if r['row'].startswith('c080-8@') and r['original_role']=='repair']
    arm = job['arm']
    seed = int(job['seed'])
    if arm=='Half':
        draws = random.Random(710000+seed+100)
        for i in range(0,len(own)-1,2):
            own[i+draws.randrange(2)]['active'] = 0
    elif arm in ('PoolOK','PoolFail','PoolAll'):
        for r,source in zip(own,pool(seed),strict=True):
            r['row'] = source[arm]
    elif arm!='Slow':
        raise ValueError(arm)
    return seq


def sampling_seeds(episode,frame):
    base = int(frame)+int(episode['eval_seed'])
    return base,base+int(episode['action_offset'])
