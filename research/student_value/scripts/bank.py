"""Registry and outcome-independent crossed CAL allocation. No test labels are read."""
from jobs import *
import collections, random
S1=OUT/'S1'
def bank():
    book=js(Y/'study/main/library.json')
    n=js(Y/'training/nearest/design.json')['assignment']
    stats=js(Y/'reports/root/rows.json')
    ds={r['case']:r['drive'] for r in read(R/'research/h2h3/stage1/design/cases.csv')}
    index=cases()
    panel=[]; menu=[]; private={}
    for c,t in index.items():
        r=stats[t];group=book['groups'].get(t,[])
        panel.append(dict(case=c,drive=ds[c],bank=int(bool(group)),K=int(r['success']),
            K_strict=int(r['success'] and r['reason']=='goal_reached' and not r['contacts']),
            candidates=len(group),retained=len(book['keep'].get(t,[]))))
        for i,k in enumerate(group):
            sample=book['samples'][k]
            menu.append(dict(case=c,drive=ds[c],candidate=i,N=int(n[t]==k),
                start=sample['f'],decisions=len(sample['decisions']),prefix=len(sample['before']),
                frames=sample['steps']-sample['f'],action_lengths=' '.join(str(len(x['xy'])) for x in sample['decisions'])))
            private[f'{c}_{i}']=k
        if t in book['keep']:private[c+'_K']=t
    write(O/'owners.json',private)
    write(O/'parents.json',{h:str(checkpoint(h)) for h in 'AB'})
    savecsv(S1/'bank/panel.csv',panel);savecsv(S1/'bank/branches.csv',menu)
    for h,tag in zip('AB',('root','joint')):
        base=js(Y/'reports'/tag/'rows.json')
        savecsv(S1/f'bank/parent_{h}.csv',[
            dict(case=c,drive=ds[c],source=tag,**{k:base[t].get(k) for k in
                ('seed','steps','contacts','reason','ds','success','comfort','efficiency')})
            for c,t in index.items()])
    write(S1/'bank/registry.json',dict(
        bank='A/main',parents={'A':'RC102/u10000','B':'A/joint, original release'},
        initialization='native expert state; new master and AdamW for each physical learner',
        candidates=len(menu),cases=sum(x['bank'] for x in panel),retain=len(book['keep']),
        rows=len(panel),K=sum(x['K'] for x in panel),K_strict=sum(x['K_strict'] for x in panel),
        inputs=['A/library (all decisions, prefixes, retention pool)','A/tune (probabilities, reliability, command units)',
                'A/nearest fixed mapping','A/proxy target and coefficients for d only','A/visual + native KV, blocks, velocities',
                'A/root and joint first autonomous reports for initial strata'],
        exclusions=['P29/P30 paused','no C commands, model or corrective search','no endpoint outcome as training label']))
def split():
    cs=read(R/'research/h2h3/stage1/design/cases.csv')
    rows=collections.defaultdict(list)
    for r in cs:rows[r['drive']].append(r['case'])
    drives=sorted(rows);mix=drives.copy();random.Random(241223).shuffle(mix)
    cal=[sorted(rows[d])[i] for i in range(max(map(len,rows.values()))) for d in drives if i<len(rows[d])][:64]
    panel=[dict(case=c,drive=d,fold=mix.index(d)%5,half=1+drives.index(d)%2,
                cal_position=1+cal.index(c) if c in cal else '') for d in drives for c in sorted(rows[d])]
    savecsv(S1/'split/development.csv',sorted(panel,key=lambda x:x['case']))
    with (R/'research/cross_domain/formal/WorldEngine/roster.csv').open(encoding='utf-8-sig') as f:
        ext=[r for r in csv.DictReader(f) if r['split']=='test']
    groups=sorted({r['group'] for r in ext});external=[]
    external_map={}
    for i,r in enumerate(sorted(ext,key=lambda r:r['scene']),1):
        c=f'w{i:03d}';external_map[c]=r
        external.append(dict(case=c,drive=f'w{groups.index(r["group"])+1:03d}',seed=r['seed']))
    write(O/'external.json',external_map)
    savecsv(S1/'split/external.csv',external)
    for h,stage in [('A','PROBE'),('B','STUDENTS')]:
        tasks=[]
        for i,c in enumerate(cal):
            d=next(x['drive'] for x in panel if x['case']==c)
            for p,offset in enumerate([0,44017,88031]):
                tasks.append(dict(stage=stage,job=f'{stage}_{c}_{offset}',block=f'{stage}_{c}',position=p,
                     case=c,drive=d,order=0,head=h,parent=h,arm=h,mode='cal',step=0,action_offset=offset,seed=0))
        savecsv(S1/f'split/{stage}.csv',tasks)
    write(S1/'split/roles.json',dict(D='NavSafe 280 on 43 known drives; derivatives inherit the source role.',
        CAL='No unused independent same-interface development roster. Five crossed folds. Exclude target fold for geometry and feedback. Round-robin by sorted drive and case, 64 cases per student.',
        offsets=[0,44017,88031],seed=0,probe=715355,fold_seed=241223,
        panel='external',domain='WorldEngine',groups=len(groups),n=len(ext),
        reason='No authorized fresh same-domain roster. Historical test only. No WorldEngine fitting, outcome access or model choice. The source groups are disjoint from D. Previous exposure precludes fresh confirmation.',
        restrictions='Keep sealed through E6. No substitution with HUGSIM or KITTI.'))
if __name__=='__main__':
    {'BANK':bank,'SPLIT':split}[sys.argv[1]]()
