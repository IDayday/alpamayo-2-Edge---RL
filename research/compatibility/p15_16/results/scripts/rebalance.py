"""Admit untouched ready blocks by live free VRAM, under a shared queue lock.

Use at dispatch time, completion/failure events, or the 600-second inspection.
It never migrates a running block or restarts training.
"""
from jobs import *
import subprocess, shlex

HOSTS = {'35e0': 'zhangt-tsinghua-35e0', 'worker-1': 'zhangt-tsinghua-worker-1',
         'worker-6': 'zhangt-tsinghua-worker-6', 'worker-7': 'zhangt-tsinghua-worker-7'}
PEAK_AND_MARGIN = 18000
phase = sys.argv[1]
policy = js(Path(os.environ['POLICY']))
core = js(Path(os.environ.get('CORE_POLICY', os.environ['POLICY'])))
HOSTS = {a:h for a,h in HOSTS.items()
         if core.get('withdrawn_container_hosts',{}).get(h,{}).get('allowed',True)
         and core.get('global_dispatch_prohibitions',{}).get(h,{}).get('new_task_dispatch_allowed',True)}
guard()
if phase == 'P16b' and not (O/'P16a/frozen.json').exists():
    raise SystemExit('P16a gate not frozen')
with claim(O/'dispatch'):
    tasks = [(i,j) for i,j in enumerate(rows('episodes'),1)
             if (j['stage'].startswith('P15') if phase=='P15' else j['stage']==phase)]
    blocks = {}
    for i,j in tasks:
        blocks.setdefault(j['block'], []).append(j)
    ready = [b for b,jj in blocks.items()
             if not (O/'blocks'/b/'owner.json').exists()
             and any(not (O/'native'/j['job']/'result.json').exists() for j in jj)
             and all(source(j['head'])!='new' or complete(O/'train'/j['head']) for j in jj)]
    if not ready:
        print('No untouched ready blocks; running block positions retain their order.', flush=True)
        raise SystemExit(0)
    candidates = []
    snapshots = []
    for alias,host in HOSTS.items():
        binding = policy['container_bindings'][host]
        remote = "hostname; cat /proc/self/cgroup; nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits"
        out = subprocess.check_output(['ssh','-n','-o','BatchMode=yes',alias,remote],text=True,timeout=30)
        if not out.startswith(binding['pod']+'\n') or binding['uid'] not in out:
            raise PermissionError('Worker identity changed: '+alias)
        for line in out.splitlines():
            fields = [x.strip() for x in line.split(',')]
            if len(fields)!=3 or not all(x.isdigit() for x in fields): continue
            gpu,free,load = map(int,fields)
            snapshots.append(dict(worker=alias,device=gpu,free_MiB=free,utilization=load))
            if free >= PEAK_AND_MARGIN:
                candidates.append(dict(alias=alias,host=host,gpu=gpu,free=free,load=load,assigned=0))
    allocations=[]
    while ready and candidates:
        candidate=min(candidates,key=lambda c:(c['load']+30*c['assigned'],-c['free']))
        block=ready.pop(0)
        port=28000+len(list((O/'dispatch').glob('admission-*.json')))*128+len(allocations)
        if port>=65000: raise RuntimeError('No unallocated service port range')
        lease=O/'blocks'/block
        lease.mkdir(parents=True,exist_ok=True)
        with (lease/'lease').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if (lease/'owner.json').exists(): continue
            owner=dict(worker=candidate['host']+'-worker-0',lane=port,device=str(candidate['gpu']))
            write(lease/'owner.json',owner)
        allocations.append(dict(block=block,port=port,worker=candidate['alias'],device=str(candidate['gpu'])))
        candidate['assigned']+=1
        candidate['free']-=PEAK_AND_MARGIN
        candidates=[c for c in candidates if c['free']>=PEAK_AND_MARGIN]
    record=dict(recorded_at=time.time(),phase=phase,peak_and_margin_MiB=PEAK_AND_MARGIN,
                snapshots=snapshots,allocations=allocations,waiting_blocks=ready)
    write(O/'dispatch'/('admission-'+str(time.time_ns())+'.json'),record)
    indices=[str(i) for i,j in tasks]
    for a in allocations:
        tag='native_'+str(a['port'])
        subprocess.run(['bash',str(Path(__file__).parent/'send.sh'),a['worker'],tag,a['device'],
                        'native',phase,str(a['port']),'1',*indices],check=True)
        pid=(O/'logs'/(tag+'.pid')).read_text().strip()
        subprocess.run(['bash',str(Path(__file__).parent/'send.sh'),a['worker'],'m'+tag,a['device'],
                        'meter',tag,pid],check=True)
    print('Dispatched',len(allocations),'blocks; waiting',len(ready),flush=True)
