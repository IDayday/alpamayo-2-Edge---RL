"""Admit only fixed new heads, dynamically sharing authorized devices."""
from jobs import *
import subprocess
alias_of=alias
HOSTS={'35e0':'zhangt-tsinghua-35e0','worker-1':'zhangt-tsinghua-worker-1','worker-6':'zhangt-tsinghua-worker-6','worker-7':'zhangt-tsinghua-worker-7'}
with claim(O/'dispatch/train'):
    pending=[j for j in runs_for(sys.argv[1] if len(sys.argv)>1 else 'all') if True and not (O/'logs'/('fit_'+j['run']+'.pid')).exists() and not complete(O/'train'/j['run']) and not blocked(j['run']) and not alias_of(j['run']) and (O/'schedules'/j['run']/'schedule.json').exists() and (j['init_source']!='new' or (O/'train'/j['init_run']/'snapshot_100.json').exists())]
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
    queue=sorted(runs_for(sys.argv[1] if len(sys.argv)>1 else 'all'),key=lambda j:(j['stage']!='P24start',j['stage'],j['seed'],j['arm']))
    for job in queue:
        tag='fit_'+job['run']
        if (O/'logs'/(tag+'.pid')).exists() or complete(O/'train'/job['run']) or blocked(job['run']) or alias_of(job['run']) or not (O/'schedules'/job['run']/'schedule.json').exists():continue
        if job['init_source']=='new' and not (O/'train'/job['init_run']/'snapshot_100.json').exists():continue
        choices=[]
        for host,cards in candidates:
            eligible=sorted([c for c in cards if c['free']>=26000],key=lambda c:(c['load']+40*c['reserved'],-c['free']))
            if len(eligible)>1:
                pair=eligible[:2];choices.append((sum(c['load']+40*c['reserved'] for c in pair),host,pair))
        if not choices:
            print('queued',job['run'],flush=True);continue
        _,host,pair=min(choices,key=lambda c:c[0])
        for c in pair:c['free']-=26000;c['reserved']+=1
        cards=','.join(str(c['gpu']) for c in pair)
        write(O/'dispatch/train'/(job['run']+'.json'),dict(run=job['run'],head=job['run'],worker=host,devices=cards,reserve_MiB_per_rank=26000,time=time.time()))
        subprocess.run(['bash',str(CODE/'send.sh'),host,tag,cards,'train',job['run']],check=True)
        print('launched',job['run'],host,cards,flush=True)
