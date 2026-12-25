"""P19/P20 job tables. Reads historical input definitions, never student outcomes."""
from collections import defaultdict
import csv
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PRE = HERE.parent/'p17_18'/'design'
H = HERE.parents[1]/'h2h3/stage1'
FRESH = (1222244,1222245)
D2=('c267','c152','c031','c051')
D3=('c133','c004','c012','c080')
ARMS={
 'D2':{'A':'c152-14','B':'c152-12','Z':'c152-14','EA':'same_as_14_at_38','EB':'same_as_12_at_38'},
 'D3':{'A':'c080-4','B':'c080-8','SA':'c080-4','SB':'c080-8'}
}


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def sentinels(retain):
    meta = {x['case']:x for x in read(H/'design/cases.csv')}
    margin = {x['case']:float(x['parent_margin']) for x in
              read(H/'frozen_predictions/forecast.csv') if x['background']=='0'}
    taken = {x['drive'] for x in retain}
    taken.update(r['drive'] for r in read(HERE.parent/'p10_12/results/P12a/branches.csv'))
    def row(c,t):
        return dict(case=c,kind=t,drive=meta[c]['drive'],parent_margin=margin[c],
                    repeat_strict=meta[c]['repeat_strict'])
    old = [row(c,'historical') for c in sorted(margin) if meta[c]['sentinel']=='1']
    taken.update(r['drive'] for r in old)
    low = []
    for c in sorted(margin,key=lambda c:(margin[c],c)):
        rec = meta[c]
        if rec['repeat_strict']=='1' and rec['drive'] not in taken:
            low.append(row(c,'low_margin'))
            taken.add(rec['drive'])
        if len(low)==4:
            break
    return old+low


def build():
    out=defaultdict(list)
    for tag in ['retain','keep']:
        out[tag]=read(PRE/(tag+'.csv'))
    out['sentinels']=sentinels(out['retain'])
    jobs={}
    def train(stage,g,s,arm,steps,source='new',draw=None):
        old=source!='new'
        key=f'p17b_{s}_D2_{arm}' if old else f'{stage.lower()}_{s}_{g}_{arm}'
        donor=ARMS[g][arm.removeprefix('X')]
        job=dict(stage=stage,group=g,run=key,source=source,seed=s,arm=arm,steps=steps,
                 init='RC102',donor=donor,donor_stream=draw or s,
                 rule=('cross' if stage=='P19a' else 'fresh'),
                 mask=('zero' if arm=='Z' else 'solo' if arm.startswith('S') else 'all'),
                 padding_group=f'{g}_{s}')
        jobs[g,s,arm]=job
        if not old:
            out['train'].append(job)
        for step in ([100] if steps==100 else [100,260]):
            head=key if old else f'{key}_k{step}'
            entry=dict(head=head,step=step,**job)
            out['heads'].append(entry)
            if not old and (step==steps or arm in ('A','B','Z')):
                out['fm4'].append(dict(stage=stage,head=head,step=step,panel='keep',
                                         noise='62001 62002 62003 62004',inference_step=10))
                out['dense'].append(dict(stage=stage,head=head,step=step,
                    bank='D2early' if arm in ('EA','EB') else g, keep_panel=0,
                    phases='0 1 2 3 4 5 6 7 8 9',K=1))
    def queue(stage,g,s,step,arms,cases,reps=2):
        for ci,c in enumerate(cases):
            for rep in range(1,reps+1):
                off=(s+ci+step//100)%len(arms)
                order=arms[off:]+arms[:off]
                if rep==2:
                    order=order[::-1]
                block=f'{stage.lower()}_{s}_k{step}_{c}_r{rep}'
                for pos,arm in enumerate(order,1):
                    job=jobs[g,s,arm]
                    h=job['run'] if job['source']!='new' else f"{job['run']}_k{step}"
                    role='own' if c in ('c152','c080') else 'peer'
                    if stage=='P20c':
                        role=next(r['kind'] for r in out['sentinels'] if r['case']==c)
                    out['episodes'].append(dict(job=f'{block}_p{pos}',stage=stage,head=h,
                        case=c,purpose=role,rep=rep,eval_seed=0,mode='full',train_seed=s,
                        block=block,position=pos,initial_head=h,swap_before_query='',
                        first_control=8,group=g,arm=arm,assignment=arm,step=step,
                        train_run=job['run'],queue_index=len(out['episodes'])+1))
    for s in (1222242,1222243):
        alt=1222243 if s==1222242 else 1222242
        for a in ('A','B','Z'):
            train('P19a','D2',s,a,100,'P17b')
        for a in ('XA','XB'):
            train('P19a','D2',s,a,100,draw=alt)
        queue('P19a','D2',s,100,['A','B','Z','XA','XB'],['c031','c267'])
    for s in FRESH:
        for arm in ('A','B','Z'):
            train('P19b','D2',s,arm,260)
        for arm in ('EA','EB'):
            train('P20a','D2',s,arm,260)
        for arm in ('A','B','SA','SB'):
            train('P20b','D3',s,arm,260)
        queue('P19b','D2',s,100,['A','B','Z'],D2)
        # All five 260-step heads run in the same blocks. No duplicate baselines.
        queue('P20a','D2',s,260,['A','B','Z','EA','EB'],D2)
        queue('P20b','D3',s,100,['A','B'],['c080'])
        queue('P20b','D3',s,260,['A','B'],['c133','c004','c012'])
        queue('P20b','D3',s,260,['A','B','SA','SB'],['c080'])
        queue('P20c','D2',s,260,['A','B','Z'],[r['case'] for r in out['sentinels']],1)
    return out


if __name__=='__main__':
    dest = Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'design'
    dest.mkdir(parents=True,exist_ok=True)
    for tag,rows in build().items():
        with (dest/(tag+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
