"""Admit only fixed new heads, dynamically sharing authorized devices."""
from jobs import *
import subprocess
alias_of=alias
HOSTS={'35e0':'zhangt-tsinghua-35e0','worker-1':'zhangt-tsinghua-worker-1','worker-6':'zhangt-tsinghua-worker-6','worker-7':'zhangt-tsinghua-worker-7'}
with claim(O/'dispatch/train'):
    pending=[j for j in runs_for(sys.argv[1] if len(sys.argv)>1 else 'all') if True and not (O/'logs'/('fit_'+j['run']+'.pid')).exists() and not complete(O/'train'/j['run']) and not blocked(j['run']) and not alias_of(j['run']) and (O/'schedules'/j['run']/'schedule.json').exists() and train_ready(j)]
    if not pending and (O/'dispatch/train/resources.json').exists():raise SystemExit(0)
    core=js(Path(os.environ['CORE_POLICY']))
    candidates=[];snapshots=[]
    for alias,host in HOSTS.items():
        if not core.get('withdrawn_container_hosts',{}).get(host,{}).get('allowed',True):continue
        text=subprocess.check_output(['ssh','-n','-o','BatchMode=yes',alias,'nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits'],text=True,timeout=30)
        baseline={(r['worker'],r['device']):r['free_MiB'] for r in js(O/'dispatch/train/resources.json')} if (O/'dispatch/train/resources.json').exists() else {}
        reserved={g:0 for g in range(8)}
        for allocation in list((O/'dispatch/train').glob('p*.json'))+list((O/'allocations').glob('*.json')):
            a=js(allocation)
            if a['worker']!=alias:continue
            tag=a.get('tag','fit_'+a.get('head',''))
            if (O/'logs'/(tag+'.rc')).exists():continue
            devices=a['devices'].split(',') if isinstance(a['devices'],str) else a['devices']
            for g in devices:reserved[int(g)]+=a.get('reserve',a.get('reserve_MiB_per_rank',0))
        cards=[]
        for row in text.splitlines():
            gpu,free,u=map(int,row.split(','));free=min(free,baseline.get((alias,gpu),free)-reserved[gpu]);cards.append(dict(gpu=gpu,free=free,load=u,reserved=0))
            snapshots.append(dict(worker=alias,device=gpu,free_MiB=free,utilization=u,time=time.time()))
        candidates.append((alias,cards))
    if not (O/'dispatch/train/resources.json').exists():write(O/'dispatch/train/resources.json',snapshots)
    write(O/'dispatch/train'/('resources-'+str(time.time_ns())+'.json'),snapshots)
    queue=sorted(runs_for(sys.argv[1] if len(sys.argv)>1 else 'all'),key=lambda j:(j['stage']!='Prefix',j['group'],j['seed'],j['arm']))
    for job in queue:
        needed=36000 if int(job['paired']) else 26000
        tag='fit_'+job['run']
        if (O/'logs'/(tag+'.pid')).exists() or complete(O/'train'/job['run']) or blocked(job['run']) or alias_of(job['run']) or not (O/'schedules'/job['run']/'schedule.json').exists():continue
        if not train_ready(job):continue
        choices=[]
        for host,cards in candidates:
            eligible=sorted([c for c in cards if c['free']>=needed],key=lambda c:(c['load']+40*c['reserved'],-c['free']))
            if len(eligible)>1:
                pair=eligible[:2];choices.append((sum(c['load']+40*c['reserved'] for c in pair),host,pair))
        if not choices:
            print('queued',job['run'],flush=True);continue
        _,host,pair=min(choices,key=lambda c:c[0])
        for c in pair:c['free']-=needed;c['reserved']+=1
        cards=','.join(str(c['gpu']) for c in pair)
        write(O/'dispatch/train'/(job['run']+'.json'),dict(run=job['run'],head=job['run'],worker=host,devices=cards,reserve_MiB_per_rank=needed,time=time.time()))
        subprocess.run(['bash',str(CODE/'send.sh'),host,tag,cards,'train',job['run']],check=True)
        print('launched',job['run'],host,cards,flush=True)
