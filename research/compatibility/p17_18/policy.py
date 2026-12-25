"""Native branch pairs and forward decision rules. No autonomous outcomes are used."""
import csv
import gzip
from functools import lru_cache
from pathlib import Path
from math import fsum

BASE = Path(__file__).resolve().parent.parent
MIX = {'Z':(0.,0.), 'A':(1.,0.), 'U':(.5,.5), 'B':(0.,1.)}
TIE = ('U','A','B')


@lru_cache(None)
def _slots(path, head):
    with gzip.open(path, 'rt', newline='') as f:
        return {(int(r['k']),int(r['rank']),int(r['slot'])):r
                for r in csv.DictReader(f) if r['run']==head}


def paired_slots(job, order):
    """One row per logical slot, paired by the source step. Rows are not averaged."""
    seed, draw = int(job['seed']), int(job['draw_seed'])
    stage = 'P14b' if job['group']=='D1' else 'P14a'
    a = _slots(BASE/'p13_14'/'results'/stage/'slots.csv.gz', job['padding_ref'])
    b = _slots(BASE/'p15_16/results/P16b/slots.csv.gz', f"p16b_{draw}_{job['b']}")
    perm = {int(r['step']):int(r['source_step']) for r in order if int(r['seed'])==seed}
    out = []
    for k in range(1,101):
        orig = perm[k] if seed!=draw else k
        for rank in range(2):
            for slot in range(4):
                key = (orig,rank,slot)
                p = a[key]
                donor = int(p['position'])==int(job['donor'])
                q = b[key] if donor else p
                out.append(dict(run=job['head'],k=k,rank=rank,slot=slot,source_step=orig,
                    role=p['role'],position=int(p['position']),is_donor=int(donor),
                    row=p['row'],row_alt=q['row'],sample=p['sample'],sample_alt=q['sample'],
                    pad_length=int(p['pad_length']),phase=a[k,rank,slot]['phase']))
    return out


def weights(row, trial):
    return MIX[trial] if int(row['is_donor']) else (1.,0.)


def probes(job):
    i = int(job['donor'])
    own = (job[f'b{i}'],job['alternate'])
    peers = tuple(job[f'b{p}'] for p in range(1,5) if p!=i)
    return own,peers


def phases(block):
    return ((block-1)%10,(block+4)%10)


def choose(job, costs, prob):
    """One policy step. costs[arm][branch] = list of per-frame tracking C,
    averaged over the two phases for this block, in frame order. Include root.
    prob[branch] = original repair sampling weights in exactly that order.
    L and G call this independently from their respective current states.
    """
    own,peers = probes(job)
    def mean(arm, branch):
        w = prob[branch]
        return fsum(v*float(p) for v,p in zip(costs[arm][branch],w))/fsum(map(float,w))
    scale = {d:mean('root',d)+1e-6 for d in own+peers}
    local = {r:min(mean(r,d)/scale[d] for d in own) for r in TIE}
    risk = {}
    for r in TIE:
        risk[r] = {}
        for d in peers:
            harm = sorted((max(0.,v-z)/scale[d]
                           for v,z in zip(costs[r][d], costs['Z'][d])), reverse=True)
            risk[r][d] = fsum(harm[:2])/len(harm[:2])
    feasible = [r for r in TIE if local[r] <= local['U']]
    if job['arm']=='L':
        pick = min(TIE, key=lambda r:(local[r],TIE.index(r)))
    elif job['arm']=='G':
        pick = min(feasible,key=lambda r:(max(risk[r].values()),local[r],TIE.index(r)))
    else:
        raise ValueError(job['arm'])
    return pick, dict(eligible=feasible,local=local,risk=risk,scale=scale)
