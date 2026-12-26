"""Server helpers. Input is the P28 Single slot log and the private A library."""
from bisect import bisect_left
from csv import DictReader
from functools import lru_cache
from gzip import open as gzopen
from itertools import accumulate
from research.compatibility.p27_28.slots import sampling_seeds


def materialize(job, book, ts, entries, slot_path):
    """slot_path is p27_28/results/Fit/slots.csv.gz, shared across all new runs."""
    menu=job['branches'].split()
    @lru_cache(None)
    def distribution(branch):
        c,b=branch.split('-')
        item=book['samples'][book['groups'][ts[c]][int(b)]]
        pairs=[(x,float(p)) for x,p in entries(item) if x['role']=='repair']
        return [x for x,p in pairs],list(accumulate(p for x,p in pairs))
    rows=[]
    with gzopen(slot_path,'rt') as f:
        for r in DictReader(f):
            if r['run']!=job['template']:
                continue
            p=int(r['position'])
            original=key=r['row']
            if p and r['sample']=='repair':
                branch=menu[p-1]
                if branch!=original.split('@')[0]:
                    choices,cdf=distribution(branch)
                    idx=bisect_left(cdf,float(r['v'])*cdf[-1])
                    key=branch+'@'+str(choices[idx]['f'])
            rows.append(dict(run=job['run'],k=int(r['k']),rank=int(r['rank']),slot=int(r['slot']),
                role=r['role'],position=p,phase=int(r['phase']),active=1,is_donor=0,
                row=key,original_row=original,old_pad=int(r['pad_length']),sample=r['sample'],
                pair=0,coin=int(r['coin']),alt_seed='',u=r['u'],v=r['v'],w=r['w']))
    return sorted(rows,key=lambda z:(z['k'],z['rank'],z['slot']))


def actor_for_query(episode, frame):
    """The expert adapter resolves the original program relative to the cut."""
    if not episode.get('expert_branch'):
        return 'student'
    if int(frame)<int(episode['cut']):
        return 'prefix'
    if episode['return_at']!='' and int(frame)>=int(episode['return_at']):
        return 'student'
    return 'program'


def intervention(native, row):
    """One prescribed open-loop forward perturbation in normalized action units."""
    v=native.float().clone()
    x=v[...,int(row['first']):int(row['stop']),:]
    x[...,0]+=float(row['accel'])
    x[...,1]+=float(row['curvature'])
    return v
