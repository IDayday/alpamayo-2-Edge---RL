"""P29/P30 queue builder. No model imports or experiment outcomes."""
from pathlib import Path
import csv
import shutil

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent/'p27_28/design'
SEEDS = (1222248,1222249)
DISCOVERY = (93001,104003)
TEST = (115021,126037)
# case, entry, alternative A-library index. Bit order X then Y.
SWAPS = {'D4': [('c017',253,5),('c024',178,7)], 'D5': [('c026',8,1),('c204',23,1)]}
ARMS = ('Start','B00','B10','B01','B11')


def write(dest, name, rows):
    with (dest/(name+'.csv')).open('w',newline='') as stream:
        w = csv.DictWriter(stream,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def rotate(menu,i):
    j=i%len(menu)
    return menu[j:]+menu[:j]


PAUSED = True  # Historical protocol only. The active queue is research/full_selection.


def make(dest):
    if PAUSED:
        raise SystemExit("P29-P30 paused. See research/full_selection/SERVER_TASK.md.")
    dest.mkdir(parents=True,exist_ok=True)
    with (OLD/'panel.csv').open() as f:
        panel = list(csv.DictReader(f))
    for name in ['keep.csv','retain.csv','panel.csv']:
        shutil.copyfile(OLD/name,dest/name)
    axes,heads,train,dense,fm4,probe = [],[],[],[],[],[]
    queue,controls = [],[]
    meta = {}
    for group,axes2 in SWAPS.items():
        orig = {r['case']:r['branch'] for r in panel if r['group']==group}
        alt = {c:f'{c}-{i}' for c,t,i in axes2}
        for axis,(c,t,i) in zip('XY',axes2):
            axes.append(dict(group=group,axis=axis,case=c,entry=t,left=orig[c],right=alt[c]))
        for seed in SEEDS:
            prefix=f'p28_{group}_{seed}_Start'
            single=f'p28_{group}_{seed}_Single'
            for arm in ARMS:
                run = prefix if arm=='Start' else single if arm=='B00' else f'p30_{group}_{seed}_{arm}'
                step = 100 if arm=='Start' else 260
                new = arm not in ('Start','B00')
                head = f'{run}_k{step}'
                src = 'new' if new else 'OLD2728'
                entry = dict(head=head,run=run,step=step,source=src,stage='Fit' if new else 'Old',
                    group=group,seed=seed,arm=arm,protect='')
                heads.append(entry)
                meta[group,seed,arm]=entry
                if new:
                    branch = orig.copy()
                    for bit,(c,_,_) in zip(arm[1:],axes2):
                        if bit=='1':
                            branch[c]=alt[c]
                    train.append(dict(run=run,stage='Fit',group=group,seed=seed,arm=arm,source=src,
                        steps=260,init_step=100,init_run=prefix,init_source='OLD2728',
                        branches=' '.join(branch.values()),rule='Single',lr_scale=1.0,paired=0,
                        padding_group=f'{group}_{seed}',capture_id='',template=single))
                    dense.append(dict(stage='Fit',head=head,step=step,bank=group,
                        branches=' '.join(list(orig.values())+list(alt.values())),keep_panel=0,
                        phases='0 1 2 3 4 5 6 7 8 9',K=1))
                    fm4.append(dict(stage='Fit',head=head,step=step,panel='keep',
                        noise='62001 62002 62003 62004',inference_step=10))
                for c,t,_ in axes2:
                    for br in (orig[c],alt[c]):
                        for delta in (0,10):
                            for offset in (730001,750007):
                                reuse = not new and br==orig[c] and delta==0
                                probe.append(dict(task=len(probe)+1,stage='Interface',group=group,case=c,
                                    branch=br,frame=t+delta,row=f'{br}@{t+delta}',head=head,
                                    step=step,seed=seed,arm=arm,action_offset=offset,
                                    inference_step=10,source='P28Probe' if reuse else 'native',
                                    sweep=int(arm=='Start')))
    for a in (-.5,0,.5):
        for k in (-2,-1,0,1,2):
            controls.append(dict(id=len(controls),accel=a,curvature=k,first=0,stop=10))

    def block(stage,g,s,c,o,items,rep=1):
        key = f'{stage}_{g}_{s}_{c}_{o}_r{rep}'
        for pos,(arm,op,branch,t,n) in enumerate(items,1):
            h=meta[g,s,arm]
            queue.append(dict(job=key+f'_p{pos}',stage=stage,head=h['head'],case=c,
                purpose=op,rep=rep,eval_seed=0,action_offset=o,suffix_offset=o,switch_frame='',
                mode='full' if not branch else 'handoff',train_seed=s,block=key,position=pos,
                initial_head=h['head'],swap_before_query='',first_control=8,group=g,arm=arm,
                assignment=op+'_'+arm,step=h['step'],train_run=h['run'],capture_id='',
                queue_index=len(queue)+1,expert_branch=branch,cut=t,expert_ticks=n,
                return_at=t+n if branch and n>0 else '',prefix_job=key+'_p1' if branch else ''))

    for i,r in enumerate(axes):
        for j,seed in enumerate(SEEDS):
            for z,o in enumerate(DISCOVERY):
                forks = [('Start',f'{side}{tag}',r[br],r['entry'],n)
                         for tag,n in [('5',5),('15',15),('Full',-1)]
                         for side,br in [('L','left'),('R','right')]]
                forks=rotate(forks,4*i+2*j+z)
                block('P29',r['group'],seed,r['case'],o,[('Start','S','','',0)]+forks)
    for stage in ('P30','Risk','Reset'):
        counter=0
        for g,pairs in SWAPS.items():
            cases = [r['case'] for r in panel if r['group']==g]
            if stage=='Risk':
                cases=['c138','c157']
            if stage=='Reset':
                cases=[pairs[1][0]]
            for c in cases:
                for seed in SEEDS:
                    for o in TEST if stage=='P30' else TEST[:1]:
                        order = rotate(ARMS,counter%5)
                        if stage=='Reset' or (counter//5)%2:
                            order = order[::-1]
                        block(stage,g,seed,c,o,[(a,'native','','',0) for a in order],2 if stage=='Reset' else 1)
                        counter+=1
    for name,rows in dict(axes=axes,train=train,heads=heads,dense=dense,fm4=fm4,interface=probe,
                          perturbations=controls,episodes=queue).items():
        write(dest,name,rows)


if __name__ == '__main__':
    import sys
    make(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'design')
