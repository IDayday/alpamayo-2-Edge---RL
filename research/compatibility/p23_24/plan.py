"""Predeclare P23 controls, training-only capture sources and P24 replication."""
from collections import defaultdict, Counter
import csv
from pathlib import Path

HERE=Path(__file__).resolve().parent
PRE=HERE.parent/'p21_22'
NOISE=(0,11003,22007)
OLD=(1222244,1222245)
FRESH=(1222246,1222247)
EARLY='8 13 18 23 28 33 38 43 48 53'
WINDOW='8 13 18 23 28 38 53 68 88 113'


def read(p):
    with p.open(newline='') as f:
        return list(csv.DictReader(f))


def build():
    tables=defaultdict(list)
    for k in ['keep','retain']:
        tables[k]=read(PRE/'design'/(k+'.csv'))
    index={(j['group'],int(j['seed']),j['arm']):j for j in read(PRE/'design/heads.csv')}
    # Only the *training* Capture records are used for supervision.
    trials=read(PRE/'results/Capture/episodes.csv')
    for seed in OLD+FRESH:
        fresh=seed in FRESH
        for g in (['D3'] if fresh else ['D3','D2']):
            d3=g=='D3'
            base='B100' if d3 else 'Z100'
            case='c080' if d3 else 'c031'
            tag=f'{g}_{seed}'
            heads={}
            def put(arm,source,run,k,stage):
                row=dict(head=f'{run}_k{k}',run=run,step=k,source=source,stage=stage,
                         group=g,seed=seed,arm=arm,protect=case)
                heads[arm]=row
                tables['heads'].append(row)
            def reuse(arm):
                r=index[g,seed,arm]
                src='OLD1920' if r['source'] in ('P19b','P20b') else 'OLD2122'
                put(arm,src,r['run'],int(r['step']),r['stage'])
            def train(arm,rule,live='',stage='P23',prefix=False):
                k=100 if prefix else 260
                run=f'{stage.lower()}_{seed}_{g}_{arm}'
                parent='RC102' if prefix else heads[base]['run']
                origin='RC102' if prefix else heads[base]['source']
                template='fresh' if fresh else index[g,seed,'Both' if d3 else 'ZB']['template']
                put(arm,'new',run,k,stage)
                job=dict(run=run,stage=stage,group=g,seed=seed,arm=arm,source='new',
                   steps=k,init_step=0 if prefix else 100,init_run=parent,init_source=origin,
                   template=template,slot_stage='P20b' if d3 else 'P19b',rule=rule,
                   lr_scale=0.5 if rule=='slow' else 1.0,protect=case,
                   capture_id=live,padding_group=tag)
                tables['train'].append(job)
                head=heads[arm]['head']
                tables['dense'].append(dict(stage=stage,head=head,step=k,bank=g,keep_panel=0,
                                             phases='0 1 2 3 4 5 6 7 8 9',K=1))
                tables['fm4'].append(dict(stage=stage,head=head,step=k,panel='keep',
                                           noise='62001 62002 62003 62004',inference_step=10))
            def queue(stage,c,arms,purpose,noises=NOISE,rep=1):
                for j,noise in enumerate(noises):
                    block=f'{stage.lower()}_{tag}_{c}_{purpose}_n{noise}_r{rep}'
                    shift=(seed+int(c[1:])+j)%len(arms)
                    order=arms[shift:]+arms[:shift]
                    if (seed+j)%2:
                        order=order[::-1]
                    for pos,arm in enumerate(order,1):
                        h=heads[arm]
                        cap=stage=='Capture'
                        tables['episodes'].append(dict(job=f'{block}_p{pos}',stage=stage,head=h['head'],
                           case=c,purpose=purpose,rep=rep,eval_seed=0,action_offset=noise,
                           mode='capture' if cap else 'full',train_seed=seed,block=block,
                           position=pos,initial_head=h['head'],swap_before_query='',first_control=8,
                           group=g,arm=arm,assignment=arm,step=h['step'],train_run=h['run'],
                           capture_id=tag if cap else '',queue_index=len(tables['episodes'])+1))
            def source(key,rep,frames):
                tr=next(z for z in trials if z['capture_id']==tag and int(z['rep'])==rep)
                tables['sources'].append(dict(id=key,old_capture=tag,source_job=tr['job'],
                   source_head=tr['head'],rep=rep,success=tr['success'],extra_frames=frames))
            if fresh:
                train('B100','fresh',stage='P24start',prefix=True)
                for rep in (1,2):
                    queue('Capture',case,['B100'],'training',(0,),rep)
                tables['capture'].append(dict(capture_id=tag,head=heads['B100']['head'],case=case,
                    clock=WINDOW,n=10,source_stage='P24start',eligible='strict_full_window',fallback='Peers'))
                train('Both','base',stage='P24')
                train('Peers','stop',stage='P24')
                train('Span','span',tag,stage='P24')
                train('Blend','blend',tag,stage='P24')
                queue('Repeat',case,list(heads),'primary')
                for c in ['c004','c012','c133']:
                    queue('Repeat',c,['Both','Span','Blend'],'peer',(0,))
            elif d3:
                for a in ('B100','Both','Peers','U','Window','Span'):
                    reuse(a)
                good=2 if seed==OLD[0] else 1
                source(tag+'_ok',good,EARLY)
                source(tag+'_fail',3-good,EARLY)
                train('FirstOK','first',tag+'_ok')
                train('FirstFail','first',tag+'_fail')
                train('Slow','slow')
                train('Half','half')
                train('Blend','blend',tag)
                queue('Mechanism',case,list(heads),'primary')
            else:
                for a in ('Z100','ZZ','AA','BB','AZ','ZA','ZB','U'):
                    reuse(a)
                if seed==OLD[1]:
                    for a in ('Stop','Window','Span'):
                        reuse(a)
                    source(tag,1,'133')
                    train('Uniform31','flat_target')
                    train('NoPre','no_pre',tag)
                    train('LivePre','live_pre',tag)
                    train('Half','half')
                    train('Blend','blend',tag)
                queue('Mechanism',case,list(heads),'primary',NOISE if seed==OLD[1] else NOISE[1:])
                risk=['AA','AZ','ZZ','ZA','ZB','U']
                if seed==OLD[1]:
                    risk+=['Blend','Half']
                queue('Risk','c157',risk,'retention',NOISE[1:])
                for c in ['c152','c051','c267']:
                    queue('Risk',c,['AZ'],'donor' if c=='c152' else 'peer',(0,))
    return tables


if __name__=='__main__':
    dest=HERE/'design'
    dest.mkdir(exist_ok=True)
    for name,rows in build().items():
        with (dest/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
        print(name,len(rows),dict(Counter(i.get('stage','') for i in rows)))
