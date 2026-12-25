"""Inspect active authorized workers every 600 seconds and admit ready blocks."""
from jobs import *
import subprocess
from collections import Counter

HOSTS={'35e0':'zhangt-tsinghua-35e0','worker-1':'zhangt-tsinghua-worker-1',
       'worker-6':'zhangt-tsinghua-worker-6','worker-7':'zhangt-tsinghua-worker-7'}
interval=600
while True:
    cursor=O/'dispatch'/'inspection_cursor.json'
    cursor.parent.mkdir(exist_ok=True)
    if cursor.exists():
        delay=interval-(time.time()-js(cursor)['time'])
        if delay>0:
            if '--follow' not in sys.argv:
                print('Next inspection in',round(delay),'seconds',flush=True)
                break
            time.sleep(delay)
    guard()
    core_path=Path(os.environ.get('CORE_POLICY',os.environ['POLICY']))
    core=js(core_path)
    instructions=(core_path.parent/'AGENTS.md').read_text()
    if 'CORE_DYNAMIC_DISPATCH_20261225' not in instructions:
        raise RuntimeError('Core dispatch instructions unavailable')
    active={line.split()[0] for line in (O/'commands').read_text().splitlines()
            if line.split()[3]!='meter' and not (O/'logs'/(line.split()[1]+'.rc')).exists()}
    timestamp=time.time()
    samples=[]
    for alias in sorted(active):
        if alias not in HOSTS: continue
        host=HOSTS[alias]
        if not core.get('withdrawn_container_hosts',{}).get(host,{}).get('allowed',True): continue
        result=subprocess.check_output(['ssh','-n','-o','BatchMode=yes',alias,
            'nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits'],
            text=True,timeout=30)
        for row in result.splitlines():
            device,used,free,util=map(int,row.split(','))
            samples.append(dict(time=timestamp,worker=alias,device=device,memory_MiB=used,
                                free_MiB=free,utilization=util,sampling='600-second snapshot'))
    dest=Path(os.environ['OUT'])/'plan'/'resource_inspections.csv'
    if samples:
        exists=dest.exists()
        with dest.open('a',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=samples[0])
            if not exists: writer.writeheader()
            writer.writerows(samples)
    completed={p.parent.name for p in (O/'native').glob('*/result.json')}
    pending=[j for j in rows('episodes') if j['job'] not in completed]
    phases={('P15' if j['stage'].startswith('P15') else j['stage']) for j in pending}
    write(cursor,dict(time=timestamp))
    print('inspection',time.strftime('%H:%M:%S'),dict(Counter(j['stage'] for j in pending)),flush=True)
    for phase in sorted(phases):
        subprocess.run([sys.executable,str(Path(__file__).parent/'rebalance.py'),phase],check=True)
    # Forward this routine inspection as a local completion notification on Lustre.
    (O/'native'/('inspection-event-'+str(time.time_ns()))).touch()
    if not pending or '--follow' not in sys.argv: break
