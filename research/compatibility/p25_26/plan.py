"""Create the fixed P25–P26 plan. No adaptive scheduling or outcome analysis."""
from pathlib import Path
from collections import defaultdict, Counter
import csv
from .slots import pool

HERE = Path(__file__).resolve().parent
PRE = HERE.parent/'p23_24'
NOISE = (33013,44017,55021,66029)
OLD = (11003,22007)
POLICIES = ('B100','Both','Peers','Slow','Half','PoolFail','PoolAll','PoolOK')


def read(p):
    with p.open(newline='') as stream:
        return list(csv.DictReader(stream))


def build():
    tables = defaultdict(list)
    index = {(z['group'],int(z['seed']),z['arm']):z for z in read(PRE/'design/heads.csv')}
    for name in ('keep','retain'):
        tables[name] = read(PRE/'design'/(name+'.csv'))
    tables['sources'] = [z for z in read(PRE/'design/sources.csv') if z['id'].startswith('D3_')]
    tables['heads'].append(dict(head='root',run='root',step=0,source='RC102',stage='Root',
                                group='Root',seed=0,arm='root',protect=''))
    heads = {('Root',0,'root'):tables['heads'][0]}

    def reuse(group,seed,arms):
        for arm in arms:
            z = dict(index[group,seed,arm])
            if z['source']=='new':
                z['source']='OLD2324'
            heads[group,seed,arm] = z
            tables['heads'].append(z)

    def queue(stage,group,seed,case,arms,purpose,noise,rep=1):
        for i,offset in enumerate(noise):
            block = f'{stage.lower()}_{group}_{seed}_{case}_{purpose}_n{offset}_r{rep}'
            at = (seed+int(case[1:])+rep+i)%len(arms)
            order = arms[at:]+arms[:at]
            if (seed+rep+i)%2:
                order = order[::-1]
            for pos,arm in enumerate(order,1):
                first,last = arm.split('>') if '>' in arm else (arm,arm)
                p,h = heads[group,seed,first],heads[group,seed,last]
                tables['episodes'].append(dict(job=f'{block}_p{pos}',stage=stage,head=h['head'],
                    case=case,purpose=purpose,rep=rep,eval_seed=0,action_offset=offset,
                    mode='swap' if first!=last else 'full',train_seed=seed,block=block,position=pos,
                    initial_head=p['head'],swap_before_query=58 if first!=last else '',first_control=8,
                    group=group,arm=arm,assignment=arm,step=h['step'],train_run=h['run'],
                    capture_id='',queue_index=len(tables['episodes'])+1))

    for seed in (1222244,1222245):
        arms = ('B100','Both','Peers','Slow','FirstOK','FirstFail')
        reuse('D3',seed,arms)
        queue('Noise','D3',seed,'c080',arms,'primary',NOISE)
        queue('Reset','D3',seed,'c080',('FirstOK','FirstFail'),'repeat',NOISE[:1],2)
        queue('Swap','D3',seed,'c080',('FirstOK>FirstFail','FirstFail>FirstOK'),'history',NOISE)
        arms = ('Z100','ZZ','ZA','ZB')
        reuse('D2',seed,arms)
        for case in ('c152','c051','c267'):
            queue('Source','D2',seed,case,arms,'donor' if case=='c152' else 'peer',
                  OLD if case=='c152' else OLD[:1])
        queue('Source','D2',seed,'c157',('Z100',),'retention',OLD)
    for case in ('c031','c152','c157','c051','c267'):
        queue('Source','Root',0,case,('root',),'parent',OLD[:1] if case in ('c051','c267') else OLD)
    for stage in ('Mechanism','Risk'):
        for z in read(PRE/'results'/stage/'episodes.csv'):
            if z['case'] not in ('c031','c157') or int(z['action_offset']) not in OLD:
                continue
            if z['arm'] not in ('Z100','ZZ','ZA','ZB'):
                continue
            tables['prior'].append(dict(path='p23_24/results/'+stage+'/episodes.csv',
                                       **{k:z[k] for k in ['job','head','case','train_seed','arm','action_offset','rep']}))

    for seed in (1222246,1222247):
        reuse('D3',seed,('B100','Both','Peers'))
        tag = f'D3_{seed}'
        for i,row in enumerate(pool(seed),1):
            tables['pool'].append(dict(seed=seed,exposure=i,**row))
        for arm in POLICIES[3:]:
            run = f'p26_{seed}_D3_{arm}'
            head = run+'_k260'
            h = dict(head=head,run=run,step=260,source='new',stage='P26',
                     group='D3',seed=seed,arm=arm,protect='c080')
            heads['D3',seed,arm] = h
            tables['heads'].append(h)
            tables['train'].append(dict(run=run,stage='P26',group='D3',seed=seed,arm=arm,
                   source='new',steps=260,init_step=100,init_run=heads['D3',seed,'B100']['run'],
                   init_source='OLD2324',template=heads['D3',seed,'Both']['run'],slot_stage='P24',
                   rule=arm,lr_scale=0.5 if arm=='Slow' else 1.0,protect='c080',capture_id='',
                   padding_group=tag))
            tables['dense'].append(dict(stage='P26',head=head,step=260,bank='D3',keep_panel=0,
                                        phases='0 1 2 3 4 5 6 7 8 9',K=1))
            tables['fm4'].append(dict(stage='P26',head=head,step=260,panel='keep',
                                      noise='62001 62002 62003 62004',inference_step=10))
        queue('Transfer','D3',seed,'c080',POLICIES,'primary',NOISE)
        queue('Reset','D3',seed,'c080',('PoolOK','PoolFail'),'repeat',NOISE[:1],2)
        for case in ('c004','c012','c133','c157'):
            queue('Side','D3',seed,case,POLICIES,'retention' if case=='c157' else 'peer',NOISE[:1])
    queue('Transfer','Root',0,'c080',('root',),'parent',NOISE)
    queue('Side','Root',0,'c157',('root',),'parent',NOISE[:1])
    return tables


if __name__=='__main__':
    dest = HERE/'design'
    dest.mkdir(exist_ok=True)
    for name,rows in build().items():
        with (dest/(name+'.csv')).open('w',newline='') as f:
            w = csv.DictWriter(f,list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
        print(name,len(rows),dict(Counter(i.get('stage','') for i in rows)))
