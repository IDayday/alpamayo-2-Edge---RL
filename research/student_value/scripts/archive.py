"""Allow-listed records only. The raw visual input, state and socket logs remain private."""
from jobs import *
import gzip,collections
def chunks(folder,name,records):
    folder.mkdir(parents=True,exist_ok=True)
    buffer=[];n=0;part=0
    def flush():
        nonlocal n,part
        if not buffer:return
        p=folder/f'{name}.{part:04d}.jsonl.gz'
        tmp=p.with_suffix('.part')
        tmp.write_bytes(gzip.compress(b''.join(buffer),compresslevel=5,mtime=0))
        tmp.replace(p);part+=1;n=0;buffer.clear()
    for r in records:
        s=(json.dumps(r,allow_nan=False,separators=(',',':'))+'\n').encode()
        if n+len(s)>3000000:flush()
        n+=len(s);buffer.append(s)
    flush()
def origin(row):return O/'native'/row['job']/row['attempt']
def export(node,dest):
    tasks=[j for p in sorted((O/'queue'/node).glob('*.json')) for j in js(p).get('tasks',[])]
    records=[]
    for t in tasks:
        d=O/'native'/t['job']
        row=js(d/'result.json');out=origin(row)
        info={k:v for k,v in row.items() if k!='attempt'}
        info.update(domain='NavSafe',attempts=sum(p.is_dir() for p in d.iterdir()),
            source=row['head'],fault=int(row.get('termination')=='contact_at_fault'),
            strict=int(bool(row.get('success') and row.get('goal') and row.get('contacts')==0)),
            score=row.get('DS'))
        records.append(info)
    if records:savecsv(dest/'episodes.csv',records)
    if node in ('PROBE','STUDENTS'):
        def raw():
            for j in records:
                d=origin(js(O/'native'/j['job']/'result.json'))
                for r in lines(d/'decisions.jsonl'):yield dict(job=j['job'],**r)
        chunks(dest,'behavior',raw())
    return records
def train_export(node,dest):
    index=[];cs={t:c for c,t in cases().items()};owners={k:v for v,k in js(O/'owners.json').items()}
    for p in sorted((O/'queue'/node).glob('*.json')):
        a=js(p)
        if a['mode']!='train':continue
        run=a['args'][0];d=O/'training'/run
        cfg=js(d/'design.json')
        result=dest/run;result.mkdir(parents=True,exist_ok=True)
        write(result/'config.json',{k:v for k,v in cfg.items() if k!='assignment'})
        write(result/'initialization.json',js(d/'initialization.json'))
        index.extend(dict(run=run,**r) for r in lines(d/'checkpoints.jsonl'))
        for rank in (0,1):
            part=js(d/f'partition{rank}.json')
            savecsv(result/f'rows_{rank}.csv',[dict(row=i,case=cs[r['token']],owner=owners[r['owner']],
               role=r['role'],frame=r['f'],alpha=' '.join(map(str,r['alpha']))) for i,r in enumerate(part['rows'])])
            savecsv(result/f'slots_{rank}.csv',[dict(k=k,slots=' '.join(map(str,x))) for k,x in enumerate(part['batches'],1)])
            chunks(result,f'steps_{rank}',(dict(attempt=i,**v) for i,path in enumerate(sorted(d.glob(f'steps_rank{rank}_*.jsonl')),1) for v in lines(path)))
    if index:savecsv(dest/'checkpoints.csv',index)
def progress(ledger,ready):
    complete=collections.Counter()
    items=[];reserved=collections.Counter()
    for path in (O/'allocations').glob('*.json'):
        a=js(path);rc=O/'logs'/(a['tag']+'.rc')
        end=rc.stat().st_mtime if rc.exists() else time.time()
        charged=round((end-a['time'])*len(a['devices'])/3600,5)
        reserved[a['node']]+=charged
        items.append(dict(node=a['node'],unit=a['unit'],attempt=a['tag'],kind=a['mode'],devices=len(a['devices']),
            start=a['time'],end=end if rc.exists() else '',gpu_slot_hours=charged,exit=rc.read_text().strip() if rc.exists() else ''))
    if items:savecsv(OUT/'resources.csv',sorted(items,key=lambda r:r['start']))
    for p in (O/'native').glob('*/result.json'):
        j=js(p)
        if j['status']=='done' and not j['fallback']:complete[j['stage']]+=1
    budget=[]
    for node in dict.fromkeys([*ledger,*ready]):
        units=[js(p) for p in (O/'queue'/node).glob('*.json')]
        paths=[O/'training'/j['args'][0]/'committed.json' for j in units if j['mode']=='train']
        budget.append(dict(node=node,state=ledger.get(node,{}).get('outcome','open'),jobs=len(units),
            new_heads=sum(p.exists() and js(p)['step']==3000 for p in paths),
            committed_updates=sum(js(p)['step'] for p in paths if p.exists()),episodes=complete[node],
            requested_episodes=sum(len(j.get('tasks',[])) for j in units),gpu_slot_hours=round(reserved[node],4)))
    savecsv(OUT/'budget.csv',budget)
    text=['# Student Value 研究进度','',time.strftime('%F %T UTC',time.gmtime()),'']
    for k,v in ledger.items():text.append(f"- {k} · {v['outcome']}　{v['reason']}")
    text+=['','就绪节点 '+('、'.join(ready) or '无'),'','在原私有工作区载入环境后执行 bash "$SV/scripts/run.sh" resume。每个训练头由已提交的双路断点恢复，已记分的回合不重跑。设备时数按任务占用时段计，多进程共享卡时会重叠。']
    (OUT/'progress.md').write_text('\n'.join(text)+'\n')
