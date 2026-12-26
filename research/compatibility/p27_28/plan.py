"""Emit the fixed queue without consulting episode results or the training service."""
from pathlib import Path
import csv
from collections import defaultdict, Counter

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / 'p25_26' / 'design'
GROUPS = {'D4': [('c003','d17',0),('c017','d29',4),('c020','d33',0),('c024','d16',0)],
          'D5': [('c026','d08',0),('c091','d42',0),('c140','d31',0),('c204','d01',0)]}
SEEDS = (1222248,1222249)
ARMS = ('Start','Single','Slow','Mean','Coin','Tail')
OFFSETS = (77041,88069)
KEEP = ('c138','c157')
CROSS = (55021,66029)


def read(p):
    with open(p,newline='') as f:
        return list(csv.DictReader(f))


def build():
    t=defaultdict(list)
    heads={}
    def add(h):
        heads[h['group'],int(h['seed']),h['arm']]=h
        t['heads'].append(h)
    for name in ('retain','keep'):
        t[name]=read(PREV / (name+'.csv'))
    for h in read(PREV/'heads.csv'):
        if h['head']=='root' or (h['group']=='D3' and h['arm'] in ('B100','Both')):
            add(h)
    def block(stage,group,seed,case,items,purpose,rep=1):
        # (physical arm, prefix offset, suffix offset), interleaved within one lane.
        i=len(t['episodes'])
        key=f'{stage}_{group}_{seed}_{case}_{i+1:03d}'
        n=len(items)
        pivot=(seed+int(case[1:])+items[0][1]+rep)%n
        seq=items[pivot:]+items[:pivot]
        if (seed+int(case[1:])+items[0][1]//10+rep)%2:
            seq=seq[::-1]
        for pos,(arm,a,b) in enumerate(seq,1):
            h=heads[group,seed,arm]
            t['episodes'].append(dict(job=f'{key}_p{pos}',stage=stage,head=h['head'],case=case,
                purpose=purpose,rep=rep,eval_seed=0,action_offset=a,suffix_offset=b,
                switch_frame=58 if stage=='P27' else '',mode='full',train_seed=seed,
                block=key,position=pos,initial_head=h['head'],swap_before_query='',first_control=8,
                group=group,arm=arm,assignment=f'{arm}_{a}_{b}',step=h['step'],train_run=h['run'],
                capture_id='',queue_index=len(t['episodes'])+1))
    for s in range(1222244,1222248):
        for arm in ('B100','Both'):
            seq=[(arm,a,b) for a in CROSS for b in CROSS]
            if arm=='Both':
                seq=seq[2:]+seq[:2]
            block('P27','D3',s,'c080',seq,'cross')
    for g,menu in GROUPS.items():
        branches=' '.join(f'{c}-{b}' for c,_,b in menu)
        for pos,(case,drive,idx) in enumerate(menu,1):
            t['panel'].append(dict(group=g,position=pos,case=case,drive=drive,branch=f'{case}-{idx}'))
        for s in SEEDS:
            prefix=f'p28_{g}_{s}_Start'
            for arm in ARMS:
                start=arm=='Start'
                stage='Prefix' if start else 'Fit'
                run=f'p28_{g}_{s}_{arm}'
                step=100 if start else 260
                head=f'{run}_k{step}'
                add(dict(head=head,run=run,step=step,source='new',stage=stage,group=g,
                         seed=s,arm=arm,protect=''))
                t['train'].append(dict(run=run,stage=stage,group=g,seed=s,arm=arm,source='new',
                    steps=step,init_step=0 if start else 100,init_run='root' if start else prefix,
                    init_source='RC102' if start else 'new',branches=branches,rule=arm,
                    lr_scale=.5 if arm=='Slow' else 1.,paired=int(arm in ('Mean','Coin','Tail')),
                    padding_group=f'{g}_{s}',capture_id='',template=prefix))
                t['dense'].append(dict(stage=stage,head=head,step=step,bank=g,branches=branches,
                    keep_panel=0,phases='0 1 2 3 4 5 6 7 8 9',K=1))
                t['fm4'].append(dict(stage=stage,head=head,step=step,panel='keep',
                                      noise='62001 62002 62003 62004',inference_step=10))
            for case,_,_ in menu:
                for off in OFFSETS:
                    block('P28',g,s,case,[(a,off,off) for a in ARMS],'repair')
            off=OFFSETS[0]
            for case in KEEP:
                block('Risk',g,s,case,[(a,off,off) for a in ARMS],'old')
            block('Reset',g,s,menu[0][0],[(a,off,off) for a in ('Mean','Tail')],'repeat',2)
        for case,_,_ in menu:
            for off in OFFSETS:
                block('Root','Root',0,case,[('root',off,off)],'repair_parent')
        for case,_,idx in menu:
            for h in t['heads']:
                if h['group'] not in (g,'Root'):
                    continue
                for off in (730001,750007):
                    t['probe'].append(dict(stage='Probe',group=g,case=case,branch=f'{case}-{idx}',
                       frame_rule='first_repair',head=h['head'],step=h['step'],seed=h['seed'],
                       arm=h['arm'],action_offset=off,inference_step=10))
    for case in KEEP:
        block('Root','Root',0,case,[('root',OFFSETS[0],OFFSETS[0])],'old_parent')
    return t


if __name__=='__main__':
    dest=HERE/'design'
    dest.mkdir(exist_ok=True)
    for name,rows in build().items():
        with open(dest/(name+'.csv'),'w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
        print(name,len(rows),dict(Counter(r.get('stage','') for r in rows)))
