"""Launch exactly the eight independent training captures in the fixed queue."""
from jobs import *
import subprocess
with claim(O/'dispatch/capture'):
    if all((O/'logs'/('native_'+str(38000+offset*4)+'.pid')).exists() for offset,j in enumerate(j for j in rows('episodes') if j['stage']=='Capture')):raise SystemExit(0)
    resources=[]
    for host in ('35e0','worker-1'):
        text=subprocess.check_output(['ssh','-n','-o','BatchMode=yes',host,
            'nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits'],text=True,timeout=30)
        for line in text.splitlines():
            gpu,free,load=map(int,line.split(','))
            resources.append(dict(worker=host,gpu=gpu,free=free,load=load,reserved=0))
    write(O/'dispatch/capture/resources.json',dict(time=time.time(),cards=resources))
    jobs=[(i,j) for i,j in enumerate(rows('episodes'),1) if j['stage']=='Capture']
    for offset,(i,j) in enumerate(jobs):
        tag='native_'+str(38000+offset*4)
        if (O/'logs'/(tag+'.pid')).exists():continue
        cards=[c for c in resources if c['free']>=20000]
        if not cards:raise RuntimeError('No admitted capture GPU')
        card=min(cards,key=lambda c:(c['load']+40*c['reserved'],-c['free']))
        card['free']-=20000;card['reserved']+=1
        block=O/'blocks'/j['block'];block.mkdir(exist_ok=True)
        owner=dict(worker=('zhangt-tsinghua-35e0' if card['worker']=='35e0' else 'zhangt-tsinghua-worker-1')+'-worker-0',lane=38000+offset*4,device=str(card['gpu']))
        write(block/'owner.json',owner)
        write(O/'allocations'/(tag+'.json'),dict(worker=card['worker'],devices=[card['gpu']],tag=tag,reserve=20000,time=time.time()))
        subprocess.run(['bash',str(CODE/'send.sh'),card['worker'],tag,str(card['gpu']),'native','Capture',str(owner['lane']),'1',str(i)],check=True)
        print('capture_started',j['job'],card['worker'],card['gpu'],flush=True)
