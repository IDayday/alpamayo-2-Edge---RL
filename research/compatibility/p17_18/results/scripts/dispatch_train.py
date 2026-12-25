"""Admit only fixed new heads, dynamically sharing authorized devices."""
from jobs import *
import subprocess
HOSTS={'35e0':'zhangt-tsinghua-35e0','worker-1':'zhangt-tsinghua-worker-1','worker-6':'zhangt-tsinghua-worker-6','worker-7':'zhangt-tsinghua-worker-7'}
with claim(O/'dispatch/train'):
    pending=[j for j in rows('train') if (len(sys.argv)<2 or j['stage']==sys.argv[1]) and not (O/'logs'/('fit_'+j['head']+'.pid')).exists() and not complete(O/'train'/j['head'])]
    if not pending:raise SystemExit(0)
    core=js(Path(os.environ['CORE_POLICY']))
    candidates=[];snapshots=[]
    for alias,host in HOSTS.items():
        if not core.get('withdrawn_container_hosts',{}).get(host,{}).get('allowed',True):continue
        text=subprocess.check_output(['ssh','-n','-o','BatchMode=yes',alias,'nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits'],text=True,timeout=30)
        cards=[]
        for row in text.splitlines():
            gpu,free,u=map(int,row.split(','));cards.append(dict(gpu=gpu,free=free,load=u,reserved=0))
            snapshots.append(dict(worker=alias,device=gpu,free_MiB=free,utilization=u,time=time.time()))
        candidates.append((alias,cards))
    if not (O/'dispatch/train/resources.json').exists():write(O/'dispatch/train/resources.json',snapshots)
    write(O/'dispatch/train'/('resources-'+str(time.time_ns())+'.json'),snapshots)
    queue=sorted([j for j in rows('train') if len(sys.argv)<2 or j['stage']==sys.argv[1]],key=lambda j:(j['arm'] not in ('L','G'),j['stage'],j['seed'],j['arm']))
    for job in queue:
        tag='fit_'+job['head']
        if (O/'logs'/(tag+'.pid')).exists() or complete(O/'train'/job['head']):continue
        choices=[]
        for host,cards in candidates:
            eligible=sorted([c for c in cards if c['free']>=18000],key=lambda c:(c['load']+40*c['reserved'],-c['free']))
            if len(eligible)>1:
                pair=eligible[:2];choices.append((sum(c['load']+40*c['reserved'] for c in pair),host,pair))
        if not choices:
            print('queued',job['head'],flush=True);continue
        _,host,pair=min(choices,key=lambda c:c[0])
        for c in pair:c['free']-=18000;c['reserved']+=1
        cards=','.join(str(c['gpu']) for c in pair)
        write(O/'dispatch/train'/(job['head']+'.json'),dict(head=job['head'],worker=host,devices=cards,reserve_MiB_per_rank=18000,time=time.time()))
        subprocess.run(['bash',str(CODE/'send.sh'),host,tag,cards,'train',job['head']],check=True)
        print('launched',job['head'],host,cards,flush=True)
