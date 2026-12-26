"""Frozen P23 controls and P24 generator. Only Capture can supply retained rows."""
import random
from research.compatibility.p19_20.slots import fresh
from research.compatibility.p21_22.slots import anchor, indices, materialize as old_slots

EARLY=tuple(range(8,54,5))
CLOCK31=(138,143,148,153,158,168,183,198,218,243)


def base_schedule(job,book,ts,entries,retain):
    if job['template']!='fresh':
        return old_slots(dict(job,rule='base'))
    # Generate the full 260-step draw even when running just k=1..100.
    j=dict(job,group='D3',arm='B',mask='all',steps=260,donor='c080-8')
    slots=fresh(j,book,ts,entries,retain)
    rows=[]
    for z in slots[int(job['init_step'])*8:int(job['steps'])*8]:
        rows.append(dict(z,original_row=z['row'],original_role=z['sample'],old_pad=0))
    return rows


def materialize(job,book,ts,entries,retain,selection=None):
    # selection is the admitted training-only gate's selection (not the entire gate).
    # The caller handles gate=0 aliases, and treats missing assets as blocked.
    rows=base_schedule(job,book,ts,entries,retain)
    action=job['rule']
    if action in ('fresh','base','slow'):
        return rows
    seed=int(job['seed'])+(100 if job['group']=='D3' else 0)
    case=job['protect']
    repair=[s for s in rows if s['original_row'].startswith(case+'-')
            and s['original_role']=='repair']
    if action=='stop':
        for s in repair:
            s['active']=0
        return rows
    if action in ('half','blend'):
        # In each pair of consecutive target exposures, keep exactly one expert.
        # The same positions are disabled in Half and replaced in Blend.
        r=random.Random(710000+seed)
        change=[repair[i+r.randrange(2)] for i in range(0,len(repair)-1,2)]
        if action=='half':
            for s in change:
                s['active']=0
            return rows
    else:
        change=repair
    if action=='flat_target':
        keys=[f'c031-6@{f}' for f in CLOCK31]
    elif action=='first':
        keys=[f"live_{job['capture_id']}@{f}" for f in EARLY]
    elif action in ('no_pre','live_pre','span','blend'):
        keys=[f"live_{job['capture_id']}@{f}" for f in selection['span']]
    else:
        raise ValueError(action)
    for s,ix in zip(change,indices(len(change),[1.]*10,seed)):
        s['row']=keys[ix]
    if action in ('no_pre','live_pre'):
        for s in rows:
            if s['original_row']=='c031-6@133':
                if action=='no_pre':
                    s['active']=0
                else:
                    s['row']=f"live_{job['capture_id']}@133"
    return rows


def sampling_seeds(episode,frame):
    """Keep simulation and general generation fixed, vary only the FM generator."""
    basic=int(episode['eval_seed'])+int(frame)
    return basic,basic+int(episode['action_offset'])
