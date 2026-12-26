"""Generate the frozen queue from P19/P20 design metadata only. No outcome reads."""
import csv
from collections import defaultdict, Counter
from pathlib import Path

HERE=Path(__file__).resolve().parent
PRE=HERE.parent/'p19_20'/'design'
SEEDS=(1222244,1222245)
# arm, train stage, source at 100, old slot template, intervention
D2=[
 ('AA','old','A','A','base'),('BB','old','B','B','base'),('ZZ','old','Z','Z','base'),
 ('AZ','P21a','A','A','donor_off'),('BZ','P21a','B','B','donor_off'),
 ('ZA','P21a','Z','A','base'),('ZB','P21a','Z','B','base'),
 ('P','P21c','Z','B','quota'),('U','P21c','Z','B','flat'),
 ('Stop','P22','Z','B','stop'),('Window','P22','Z','B','window'),('Span','P22','Z','B','span')]
D3=[
 ('Both','old','B','B','base'),('Self','P21b','B','B','self'),
 ('Peers','P21b','B','B','peers'),('K','P21b','B','B','keep'),
 ('P','P21c','B','B','quota'),('U','P21c','B','B','flat'),
 ('Window','P22','B','B','window'),('Span','P22','B','B','span')]


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def build():
    old={(q['group'],int(q['seed']),q['arm'],int(q['step'])):q for q in read(PRE/'heads.csv')}
    out=defaultdict(list)
    for tag in ['keep','retain']:
        out[tag]=read(PRE/(tag+'.csv'))
    def prior(g,s,a,k):
        return old[g,s,a,k]['head']
    for seed in SEEDS:
        for group,arms in [('D2',D2),('D3',D3)]:
            protect,caparm,cut,clock=(
                ('c031','Z',138,'138 143 148 153 158 168 183 198 218 243') if group=='D2'
                else ('c080','B',113,'8 13 18 23 28 38 53 68 88 113'))
            panel=f'{group}_{seed}'
            source=prior(group,seed,caparm,100)
            old_stage='P19b' if group=='D2' else 'P20b'
            registry={}
            def add(a,stage,pre,template,mode,k):
                parent=old[group,seed,pre,100]
                oldrun=old[group,seed,template,260]['run']
                reuse=stage=='old'
                run=parent['run'] if reuse else f'{stage.lower()}_{seed}_{group}_{a}'
                head=prior(group,seed,pre,k) if reuse else f'{run}_k{k}'
                job=dict(run=run,stage=old_stage if reuse else stage,group=group,seed=seed,
                    arm=a,source=old_stage if reuse else 'new',steps=k,init_step=0 if reuse else 100,
                    init_run=parent['run'],template=oldrun,slot_stage=old_stage,rule=mode,
                    protect=protect,capture_id=panel if mode in ('window','span') else '',
                    padding_group=panel)
                registry[a]=dict(head=head,step=k,**job)
                out['heads'].append(registry[a])
                if not reuse:
                    out['train'].append(job)
                    out['dense'].append(dict(stage=stage,head=head,step=k,bank=group,keep_panel=0,
                                              phases='0 1 2 3 4 5 6 7 8 9',K=1))
                    out['fm4'].append(dict(stage=stage,head=head,step=k,panel='keep',
                                           noise='62001 62002 62003 62004',inference_step=10))
            for a,stage,pre,post,mode in arms:
                add(a,stage,pre,post,mode,260)
            for a in (['Z'] if group=='D2' else ['A','B','SA','SB']):
                add(a+'100','old',a,a,'base',100)
            out['capture'].append(dict(capture_id=panel,head=source,case=protect,
                    clock=clock,n=10,source_stage=old_stage,eligible='strict_full_window',
                    fallback='stop' if group=='D2' else 'Peers'))
            def queue(stage,case,choices,purpose,reps,mode='full'):
                for rep in range(1,reps+1):
                    shift=(seed+int(case[1:]))%len(choices)
                    order=choices[shift:]+choices[:shift]
                    if rep==2:
                        order=order[::-1]
                    block=f'{stage.lower()}_{panel}_{case}_{purpose}_r{rep}'
                    for pos,label in enumerate(order,1):
                        start,end=label.split('>') if mode=='swap' else (label,label)
                        row=registry[end]
                        out['episodes'].append(dict(job=f'{block}_p{pos}',stage=stage,head=row['head'],
                            case=case,purpose=purpose,rep=rep,eval_seed=0,mode=mode,train_seed=seed,
                            block=block,position=pos,initial_head=registry[start]['head'],
                            swap_before_query=cut if mode=='swap' else '',first_control=8,group=group,
                            arm=label,assignment=label,step=row['step'],train_run=row['run'],
                            capture_id=panel if mode=='capture' else '',queue_index=len(out['episodes'])+1))
            queue('Capture',protect,[caparm+'100'],'training',2,'capture')
            labels=[a[0] for a in arms]
            queue('Endpoint',protect,labels,'primary',2)
            if group=='D2':
                queue('Endpoint','c157',labels,'old_success',1)
                queue('Repeat','c157',['AA','BB','ZZ'],'old_success',1)
                queue('Endpoint','c152',labels,'donor',1)
                for c in ['c267','c051']:
                    queue('Endpoint',c,['AA','BB','ZZ','ZA','ZB','Stop','Window','Span'],'peer',1)
                queue('Swap',protect,['AA>BB','BB>AA'],'history',2,'swap')
            else:
                queue('Early',protect,['A100','B100','SA100','SB100'],'early',2)
                for c in ['c004','c012','c133']:
                    queue('Endpoint',c,['Both','Peers','Window','Span'],'peer',1)
                queue('Swap',protect,['B100>Both','Both>B100'],'history',2,'swap')
    return out


if __name__=='__main__':
    d=HERE/'design'
    d.mkdir(exist_ok=True)
    for name,items in build().items():
        with (d/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,list(items[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(items)
        print(name,len(items),dict(Counter(i.get('stage','') for i in items)))
