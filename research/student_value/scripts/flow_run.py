"""The single ledger writer. Runs in the coordinating session with detached, leased workers."""
from dispatch import *
import archive,flow
import traceback,datetime
LEDGER=OUT/'ledger.json'
def ledger():return js(LEDGER) if LEDGER.exists() else {}
def git(*args,check=True):
    return sp.run(['git','-c','core.hooksPath=/dev/null',*args],cwd=R,check=check)
def publish(label):
    paths=['research/student_value/scripts','research/student_value/results']
    git('add','--',*paths)
    if git('diff','--cached','--quiet','--',*paths,check=False).returncode:
        git('commit','-q','--only','-m','Student Value · '+label,'--',*paths)
    git('push','origin','HEAD:main')
    (O/'pending_push').unlink(missing_ok=True)
def record(n,outcome,reason,path,panel=None):
    (O/'pending_push').write_text(n)
    cmd=['python3',str(SV/'flow.py'),'record',n,outcome,'--why',reason,'--evidence',str(path.relative_to(R))]
    if panel:cmd+=['--panel',panel]
    sp.run(cmd,check=True,stdout=sp.DEVNULL)
    nexts=jsnext();archive.progress(ledger(),nexts)
    print(n,outcome,reason,flush=True);publish(n+' '+outcome)
def jsnext():
    return json.loads(sp.check_output(['python3',str(SV/'flow.py'),'next']))['next']
def preparation(n):
    if n=='BANK':
        if not (OUT/'S1/bank/registry.json').exists():sp.run([sys.executable,str(CODE/'bank.py'),n],check=True)
        return 'done','固定 RC102、原 joint、A 库与初始分组。',OUT/'S1/bank/registry.json'
    if n=='SPLIT':
        if not (OUT/'S1/split/roles.json').exists():sp.run([sys.executable,str(CODE/'bank.py'),n],check=True)
        return 'done','D 按 drive 交叉校准。WorldEngine 只作历史外域复核。',OUT/'S1/split/roles.json','external'
    if n=='ENGINE':
        p=OUT/'S1/engine.json'
        write(p,dict(entry='scripts/run.sh',modes=['all','resume','status','pause','NODE'],
            native=dict(hz=10,warm=[0,5],first=8,period=5,steps=10,seed=0,trajectories=1),
            train=dict(recipe='original A',ranks=2,batch=[5,3],steps=3000,depth=5,ns=4,mode='tracking',
                lr=8e-6,warm=80,cool=900,cap=0,preserve=1,clip=1,weight_decay=0,
                optimizer='FP32 master / fused AdamW',save=500),
            analysis='paired.estimate on the full predeclared panel, drive bootstrap and delete-one',
            calibration=dict(projection='Philox independent Gaussian, 512 columns, seed 241223 plus consecutive 131072-row block, sd=1/sqrt(512)',
                parameters='last five layers + output norm + action output, module order',
                behavior='effective LQR commands and pace on real observations, independent action RNG 715355+frame',
                PAD='independent logged SDC 64-frame future at first controlled observation; native tracker targets; one reference per scene, outcome averaged over offsets',
                CUPID='no exact density, velocity squared proxy only on complete native action blocks',
                FM='strict 64-step labels at four segment midpoints, 32 paired draws, no fabricated tail',
                geometry='OOF weighted per-decision N and retention gradients, full phase rotation average',
                guard='OOF successful calibration drives intersected with the common A retention inputs; original anchor probabilities'),
            recovery='shared private queue, flock, PID and committed rank states; completion events and 600 s resource snapshots'))
        return 'done','适配 A 配方、配对分析、单策略原生评测、租约和双路恢复。',p
def release_probe(n):
    h='A' if n=='PROBE' else 'B'
    add_native(n,read(OUT/'S1/split'/f'{n}.csv'))
    panel=read(OUT/'S1/bank/panel.csv')
    for r in sorted(panel,key=lambda x:-int(x['candidates'])):
        if int(r['bank']):
            c=r['case']
            putjob(n,f'{h}_branch_{c}','features',[h,c],[18200],priority=0 if int(r['candidates'])>=16 else 2)
    keep=[r['case'] for r in panel if int(r['retained'])]
    for i in range(0,len(keep),6):putjob(n,f'{h}_keep_{i:03d}','features',[h,*keep[i:i+6]],[18200],priority=2)
def step(n,work,done):
    if work['action']=='skip':
        p=OUT/'decisions'/f'{n}.json'
        write(p,dict(node=n,outcome='skip',reason=work['reason'],parents={k:ledger()[k] for k in flow.TASKS[n][0]}))
        return 'skip',work['reason'],p
    if n in ('BANK','ENGINE','SPLIT'):return preparation(n)
    q=O/'queue'/n
    if n in ('PROBE','STUDENTS'):
        if not (q/'released').exists():
            release_probe(n);(q/'released').touch();return
        for p in q.glob(n+'_*.json'):
            if p.stem not in done:continue
            for j in js(p)['tasks']:
                d=O/'native'/j['job']
                rr=js(d/'result.json')
                if (d/rr['attempt']/'tangents.json').exists() or rr.get('fallback'):continue
                putjob(n,'replay_'+j['job'],'recover',[j['job']],[12600],priority=2,files=['native/'+j['job']+'/result.json'])
        if any(p.stem not in done for p in q.glob('*.json')):return
    if n in ('FACTORS','E2','E3','E4','E5','E6','TEST') and (q/'released').exists():
        if any(p.stem not in done for p in q.glob('*.json')):return
    path=O/'decisions'/(n+'.json')
    if not path.exists():
        sp.run([sys.executable,str(CODE/'nodes.py'),n],check=True)
    if path.exists():
        z=js(path);return z['outcome'],z['reason'],OUT/z['evidence']
def rollout(mode):
    if mode=='status':
        live,done,wait=pending();print(json.dumps(dict(ledger=ledger(),ready=jsnext(),running=len(live),
                 done=len(done),waiting=len(wait),paused=(O/'PAUSE').exists()),ensure_ascii=False));return
    if mode=='pause':
        (O/'PAUSE').touch()
        return
    if mode=='resume':(O/'PAUSE').unlink(missing_ok=True)
    if mode not in ['all','resume',*flow.TASKS]:raise ValueError(mode)
    (O/'controller').mkdir(exist_ok=True)
    lease=(O/'controller/lease').open('a')
    try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:print('Existing coordinator owns queue');return
    (O/'controller/pid').write_text(str(os.getpid()))
    last=0;blocked=set()
    def reload_code(*_):
        signals.put(('reload',''))
    import signal
    signal.signal(signal.SIGUSR1,reload_code)
    while True:
        guard()
        if (O/'reload').exists():signals.put(('reload',''))
        if (O/'pending_push').exists():publish((O/'pending_push').read_text())
        todo=jsnext()
        if not todo or mode in ledger():return
        if mode in flow.TASKS:
            if mode not in todo:raise ValueError('Unreleased node '+mode)
            todo={mode:todo[mode]}
        _,done,_=pending();changed=False
        for n,work in todo.items():
            if n in blocked:continue
            try:
                q=O/'queue'/n/'released'
                newly=not q.exists()
                result=step(n,work,done)
                if newly and q.exists():
                    schedule(False)
            except Exception:
                traceback.print_exc();blocked.add(n)
                append(O/'faults.jsonl',dict(node=n,at=time.time(),reason=traceback.format_exc()))
                continue
            if result:
                record(n,*result);changed=True
                print('released by ledger',list(jsnext()),flush=True)
        if changed:continue
        inspect=time.time()-last>=600
        live,done=schedule(inspect)
        if inspect:last=time.time();archive.progress(ledger(),todo)
        if blocked:
            with (OUT/'progress.md').open('a') as f:
                print('\n技术中断待恢复　'+'、'.join(sorted(blocked))+'。其余满足依赖的任务继续执行。',file=f)
        if all(n in blocked for n in todo):raise RuntimeError('Technical intervention needed '+str(blocked))
        try:
            event=signals.get(timeout=max(.01,last+600-time.time()))
            if event[0]=='reload' or (O/'reload').exists():
                (O/'reload').unlink(missing_ok=True)
                for p in listeners.values():
                    if p is not None and p.poll() is None:p.terminate()
                lease.close()
                os.execv(sys.executable,[sys.executable,'-u',str(CODE/'flow_run.py'),mode])
            # Coalesce simultaneous completions. This is a one-shot, event-triggered refill.
            if event[0]=='exit':
                f=O/'logs'/(event[1]+'.rc')
                if f.exists() and f.read_text().strip()!='0':print('runtime error',event,flush=True)
            until=min(last+600,time.time()+6)
            while time.time()<until:
                try:signals.get(timeout=until-time.time())
                except queue.Empty:break
        except queue.Empty:pass
if __name__=='__main__':
    try:rollout(sys.argv[1])
    except InterruptedError:print('dispatch paused')
    finally:
        for v in listeners.values():
            if v is not None and v.poll() is None:v.terminate()
