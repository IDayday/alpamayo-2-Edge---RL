"""Shared memory reservations and dynamic admission within the retained resource pool."""
from jobs import *
import subprocess,shlex
HOSTS={'35e0':'zhangt-tsinghua-35e0','worker-1':'zhangt-tsinghua-worker-1','worker-6':'zhangt-tsinghua-worker-6','worker-7':'zhangt-tsinghua-worker-7'}
def commands():
    p=O/'commands'
    return [s.split() for s in p.read_text().splitlines()] if p.exists() else []
def active():return {r[0] for r in commands() if not (O/'logs'/(r[1]+'.rc')).exists()}
def capacity(hosts):
    Path('/mnt/project/AGENTS.md').read_text().split('<!-- END CORE_DYNAMIC_DISPATCH_20261225 -->')[0]
    core=js(Path(os.environ['CORE_POLICY']));out=[]
    base=js(O/'dispatch/baseline.json') if (O/'dispatch/baseline.json').exists() else {}
    for host in hosts:
        if not core.get('withdrawn_container_hosts',{}).get(HOSTS[host],{}).get('allowed',True):continue
        allocations=[];roots=[]
        for path in (O/'allocations').glob('*.json'):
            a=js(path)
            if a['worker']==host and not (O/'logs'/(a['tag']+'.rc')).exists():
                allocations.append(a);pid=O/'logs'/(a['tag']+'.pid')
                if pid.exists():roots.append(int(pid.read_text().strip()))
        command='python3 '+shlex.quote(str(CODE/'gpu_meter.py'))+' '+shlex.quote(json.dumps(roots))
        try:
            raw=subprocess.check_output(['ssh','-n','-o','BatchMode=yes','-o','ConnectTimeout=15',host,command],text=True,timeout=30)
            measurements=json.loads(raw)
        except (subprocess.SubprocessError,OSError,ValueError) as exc:
            with (O/'resources.jsonl').open('a') as f:print(json.dumps(dict(time=time.time(),worker=host,event='resource_query_error',error=type(exc).__name__)),file=f)
            continue
        reserves={g:0 for g in range(8)}
        for p in (O/'allocations').glob('*.json'):
            a=js(p)
            if a['worker']==host and not (O/'logs'/(a['tag']+'.rc')).exists():
                for g,amount in zip(a['devices'],a['reserve']):reserves[int(g)]+=amount
        for r in measurements:
            g=r['gpu'];free=r['actual_free'];key=host+':'+str(g)
            # Current private process trees distinguish owned allocations from external occupancy.
            # Full peak+margin reservations remain charged even before a child allocates CUDA memory.
            base[key]=free+r['owned_MiB']
            out.append(dict(worker=host,gpu=g,load=r['load'],free=min(free,base[key]-reserves[g]),
                actual_free=free,used=r['used'],owned_MiB=r['owned_MiB'],owned_processes=r['owned_processes'],
                external_MiB=max(0,r['used']-r['owned_MiB']),reserved=reserves[g],added=0))
    write(O/'dispatch/baseline.json',base)
    with (O/'resources.jsonl').open('a') as f:
        for r in out:print(json.dumps(dict(time=time.time(),**r)),file=f)
    return out

def card(cards,need):
    options=[c for c in cards if c['free']>=need]
    return min(options,key=lambda c:(c['load']+35*c['added'],-c['free'])) if options else None

def launch(cards,tag,mode,args,reserves):
    host=cards[0]['worker']
    write(O/'allocations'/(tag+'.json'),dict(worker=host,devices=[c['gpu'] for c in cards],reserve=reserves,tag=tag,mode=mode,args=list(args),time=time.time()))
    subprocess.run(['bash',str(CODE/'send.sh'),host,tag,','.join(str(c['gpu']) for c in cards),mode,*map(str,args)],check=True)
    for c,r in zip(cards,reserves):c['free']-=r;c['added']+=1
    print('launched',tag,host,[c['gpu'] for c in cards],flush=True)

def fit_pair(cards,needs):
    choices=[]
    for host in HOSTS:
        if host not in ('worker-1','worker-7'):continue # Original C KV residents; other hosts remain eligible for native evaluation.
        local=[c for c in cards if c['worker']==host]
        for c0 in local:
            if c0['free']<needs[0]:continue
            for c1 in local:
                if c1 is c0 or c1['free']<needs[1]:continue
                choices.append((c0['load']+c1['load']+35*(c0['added']+c1['added']),-(c0['free']+c1['free']),[c0,c1]))
    return min(choices,key=lambda x:x[:2])[2] if choices else None
