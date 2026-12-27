"""Persistent shared reservations. Refill at exit events or ten-minute inspections."""
from jobs import *
import subprocess as sp, shlex, threading,queue,collections
from concurrent.futures import ThreadPoolExecutor
HOSTS=js(O/'hosts.json')
TEMPORARY=temporary_workers()
HOSTS.update({h:lease['target'] for h,lease in TEMPORARY.items()})
def admitted(h,j):
    if h not in TEMPORARY:return True
    lease=TEMPORARY[h]
    return (j['mode'] in lease['modes'] and j['node'] in lease['nodes']
            and lease['since']<=time.time()<lease['until']-lease['drain_seconds'])
ssh=['ssh','-n','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','ServerAliveInterval=25','-o','ServerAliveCountMax=3']
signals=queue.Queue()
listeners={}
def listen(h):
    p=sp.Popen([*ssh,h,'source '+shlex.quote(str(O/'env'))+'\nexec python3 -u '+shlex.quote(str(CODE/'notifications.py'))],
          stdout=sp.PIPE,text=True)
    listeners[h]=p
    for line in p.stdout:
        if line.strip().endswith('.rc'):signals.put(('exit',line.strip()[:-3]))
    p.wait()
def resources(h,active):
    tree=[a for a in active if a['worker']==h]
    roots={}
    for a in tree:
        pid=O/'logs'/(a['tag']+'.pid')
        if pid.is_file() and pid.read_text().strip():roots[a['tag']]=int(pid.read_text().strip())
    cmd=shlex.join(['python3',str(CODE/'gpu_meter.py'),json.dumps(list(roots.values()))])
    try:
        sample=json.loads(sp.check_output([*ssh,h,cmd],text=True,timeout=38))
        binding=binding_for(HOSTS[h])
        if sample['host']!=binding['pod'] or binding['uid'] not in sample['cgroup']:raise PermissionError('stale identity')
    except (sp.SubprocessError,OSError,ValueError,KeyError) as exc:
        append(O/'resources.jsonl',dict(time=time.time(),worker=h,event='admission_error',error=type(exc).__name__))
        return []
    charges=collections.Counter();ram=0
    for a in tree:
        tag=a['tag'];rc=O/'logs'/(tag+'.rc')
        if rc.exists():continue
        if time.time()-a['time']>180 and roots.get(tag) not in sample['pids']:
            rc.write_text('125\n');signals.put(('lost',tag));continue
        for g,r in zip(a['devices'],a['reserve']):charges[g]+=r
        if a.get('ram') and time.time()-a['time']<300:ram+=a['ram']
    cards=[]
    for t in sample['cards']:
        g=t['gpu'];free=t['actual_free']
        row=dict(t,worker=h,free=min(free,free+t['owned_MiB']-charges[g]),reserved=charges[g],added=0,
                 available_host_MiB=sample['mem']-ram)
        append(O/'resources.jsonl',dict(time=time.time(),**row));cards.append(row)
    return cards

def emit(h,group):
    guard()
    cmd=['set -eu','umask 077','source '+shlex.quote(str(O/'env'))]
    for a in group:
        args=[a['tag'],','.join(map(str,a['devices'])),a['mode'],*map(str,a['args'])]
        cmd.extend(['test ! -e "$O/PAUSE"','test ! -e "$O/STOP"',
            shlex.join(['setsid','bash',str(CODE/'task.sh'),*args])+' >'+shlex.quote(str(O/'logs'/a['tag']))+' 2>&1 </dev/null &'])
    try:sp.run([*ssh,h,'\n'.join(cmd)],check=True,timeout=65)
    except sp.SubprocessError as exc:append(O/'resources.jsonl',dict(time=time.time(),event='launch_unknown',worker=h,error=type(exc).__name__))

# Only immutable dispatch records and completed attempts are memoized.
# Live reservations, policies, holds and pause signals always come from the shared workspace.
from functools import lru_cache
@lru_cache(None)
def allocation(p):return js(p)
def history():
    return [allocation(p) for p in (O/'allocations').glob('*.json')]
finished={}
def exitcode(tag):
    if tag not in finished:
        try:v=(O/'logs'/(tag+'.rc')).read_text().strip()
        except FileNotFoundError:return None
        if v:finished[tag]=v
    return finished.get(tag)
@lru_cache(None)
def jobs_in_block(p):return js(p)

def pending():
    hist=history()
    live=[];fail=collections.Counter();done=set()
    for a in hist:
        code=exitcode(a['tag'])
        if code is None:live.append(a)
        elif code=='0':done.add(a['unit'])
        elif code!='75':fail[a['unit']]+=1
    active={a['unit'] for a in live}
    jobs=[]
    for root in (O/'queue').iterdir():
        if not (root/'released').exists():continue
        for f in root.glob('*.json'):
            if f.stem in active or f.stem in done:continue
            j=jobs_in_block(f).copy()
            if all(ready(head) for head in j.get('requires',[])):
                if any(not (O/p).exists() for p in j.get('files',[])):continue
                j['tries']=fail[j['unit']]
                jobs.append(j)
    return live,done,sorted(jobs,key=lambda j:(j.get('priority',2),j['unit']))

def choose(j,cards):
    needs=j['reserve'];ram=j.get('ram',0)
    options=[]
    for a in cards:
        if not admitted(a['worker'],j):continue
        if a['free']<needs[0] or a['available_host_MiB']<ram+3072:continue
        if j.get('avoid') and a['worker'] in j['avoid']:continue
        for b in cards if len(needs)==2 else [None]:
            if b and (b is a or b['worker']!=a['worker'] or b['free']<needs[1]):continue
            g=[a,b] if b else [a]
            options.append((sum(t['load']+35*t['added'] for t in g),-sum(t['free'] for t in g),g))
    return min(options,key=lambda o:o[:2])[-1] if options else None

def schedule(inspect=False):
    guard()
    with claim(O/'dispatch'):
        text=Path(os.environ['CORE_TEXT']).read_text().split('<!-- END CORE_DYNAMIC_DISPATCH_20261225 -->')[0]
        policy=js(Path(os.environ['CORE_POLICY']))
        core=policy['core_dynamic_dispatch_policy']
        live,done,queue0=pending()
        held=js(O/'holds.json') if (O/'holds.json').exists() else {}
        queue0=[j for j in queue0 if j['tries']<held.get(j['unit'],2)]
        workers={a['worker'] for a in live}
        pool=[h for h in HOSTS if (any(admitted(h,j) for j in queue0) or (inspect and h in workers))
              and (h not in TEMPORARY or time.time()<TEMPORARY[h]['until'])
              and policy.get('withdrawn_container_hosts',{}).get(HOSTS[h],{}).get('allowed',True)]
        batch=collections.defaultdict(list)
        with ThreadPoolExecutor(max_workers=max(len(HOSTS),1)) as executor:
            cards=[x for group in executor.map(lambda h:resources(h,live),pool) for x in group]
            count=len(history())
            for j in queue0:
                if j['mode']=='features':
                    # A full measured peak just above 10 GiB. Allow another 5 GiB
                    # for B's second native trajectory and projection scratch.
                    j=dict(j,reserve=[15500])
                team=choose(j,cards)
                if not team and j['mode']=='train' and j['reserve'][0]>16000:
                    # Only storage placement changes. Use the same CPU-backed
                    # bank as MIX if the full KV bank would block a free pair.
                    info=js(O/'training'/j['args'][0]/'prepared.json')
                    host=sum(x['kv_mib'] for x in info['ranks'])+30000
                    alternate=dict(j,reserve=[14000,14000],ram=host,args=[j['args'][0],'host'])
                    team=choose(alternate,cards)
                    if team:j=alternate
                if not team:continue
                if j['mode']=='train':
                    if (O/'pending_push').exists():raise RuntimeError('missing frozen upload')
                    if js(OUT/'ledger.json').get('L'+j['node'][1:],{}).get('outcome')!='done':
                        raise RuntimeError('unreleased training stage')
                h=team[0]['worker'];mode=j['mode'];count+=1
                tag=f"{j['unit']}_{count:06d}";args=j['args'].copy()
                if mode in ['native','external']:
                    block=O/'blocks'/j['unit']
                    owner=block/'placement.json'
                    placed=js(owner) if owner.exists() else None
                    if placed and any((O/'native'/t['job']/'result.json').exists() for t in j['tasks']):
                        team=[a for a in cards if admitted(a['worker'],j) and a['worker']==placed['worker'] and a['gpu']==placed['device'] and a['free']>=j['reserve'][0]]
                        if not team:continue
                        h=team[0]['worker'];port=placed['lane']
                    else:
                        port=20200+count
                        write(owner,dict(worker=h,device=team[0]['gpu'],lane=port))
                    args.append(port)
                a=dict(unit=j['unit'],tag=tag,worker=h,devices=[x['gpu'] for x in team],mode=mode,
                        node=j['node'],args=args,reserve=j['reserve'],ram=j.get('ram',0),time=time.time())
                for card,r in zip(team,j['reserve']):card['free']-=r;card['added']+=1
                for card in cards:
                    if card['worker']==h:card['available_host_MiB']-=a['ram']
                write(O/'allocations'/(tag+'.json'),a);batch[h].append(a)
            for h in (workers|set(batch)) & {c['worker'] for c in cards}:
                if h not in listeners or listeners[h] is not None and listeners[h].poll() is not None:
                    listeners[h]=None;threading.Thread(target=listen,args=(h,),daemon=True).start()
            list(executor.map(lambda x:emit(*x),batch.items()))
        if batch or inspect:
            print(time.strftime('%FT%TZ',time.gmtime()),'live',len(live),'done',len(done),
                  'ready before refill',len(queue0),'released',sum(map(len,batch.values())),flush=True)
        return live,done

def putjob(node,unit,mode,args,reserve,**kw):
    path=O/'queue'/node/(unit+'.json')
    if not path.exists():write(path,dict(node=node,unit=unit,mode=mode,args=args,reserve=reserve,**kw))
def add_native(node,episodes):
    latency={r['case']:float(r['steps']) for r in read(OUT/'S1/bank/parent_A.csv')}
    groups=collections.defaultdict(list)
    for j in episodes:groups[j['block']].append(j)
    for i,(key,tasks) in enumerate(groups.items()):
        cal=tasks[0]['mode']=='cal'
        putjob(node,key,'native',[node,key],[24400 if cal else 20000],
            tasks=sorted(tasks,key=lambda x:int(x['position'])),requires=list({r['head'] for r in tasks}),priority=1.0 if cal else (1.0-latency.get(tasks[0]['case'],0)*.0005+(i%280)*1e-8))
