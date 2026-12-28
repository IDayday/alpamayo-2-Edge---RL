"""Publish all permitted endpoints before one paired native evaluation batch."""
from common import *
import subprocess,shlex,concurrent.futures as cf
import dispatch

def execute(runs,budget,nodes):
 for p in(WORK/'lanes').glob('*/launch.json'):(p.parent/'DRAIN').touch()
 pending=list(runs);running={};fails={};last=0
 with cf.ThreadPoolExecutor(max_workers=len(runs))as pool:
  while pending or running:
   guard()
   for name in list(pending):
    if(WORK/'training'/name/'3000.pt').exists():pending.remove(name)
   for host in dispatch.hosts():
    if not pending:break
    m=dispatch.sample(host)
    busy={g for _,h,gg in running.values() if h==host for g in gg}
    cards=[(int(x[0]),int(x[1]),int(x[2]))for x in (v.split(',')for v in m['gpu'].splitlines())if int(x[1])>=64000 and int(x[0])not in busy]
    # Host-bank footprint follows the original N partitions, approximately 100 GiB per head.
    memcmd="python3 -c "+shlex.quote("print(next(int(l.split()[1]) for l in open('/proc/meminfo') if l.startswith('MemAvailable:'))//1024)")
    free_ram=int(subprocess.check_output(dispatch.SSH+[host,memcmd],text=True,timeout=20))
    free_ram-=sum(102400 for _,h,_ in running.values() if h==host)
    cards.sort(key=lambda x:(x[2],-x[1]))
    while pending and len(cards)>=2 and free_ram>=112640:
     gpu=[x[0]for x in cards[:2]];cards=cards[2:];name=pending.pop(0);free_ram-=102400
     command='export G_DEADLINE='+str(dispatch.deadline_for(host))+';source '+shlex.quote(str(WORK/'env'))+';export CUDA_VISIBLE_DEVICES='+','.join(map(str,gpu))+';bash "$P/env.sh" -m torch.distributed.run --standalone --nproc_per_node=2 "$CODE/train.py" '+shlex.quote(name)
     attempt=WORK/'training'/name/'attempts'/str(time.time_ns());put(attempt/'launch.json',dict(host=host,gpus=gpu,time=time.time(),command=command))
     def call(host=host,command=command,name=name,attempt=attempt):
      with open(WORK/'training'/name/'launch.log','a')as log:rc=subprocess.run(dispatch.SSH+[host,command],stdout=log,stderr=subprocess.STDOUT).returncode
      put(attempt/'exit.json',dict(rc=rc,time=time.time()));return rc
     running[name]=(pool.submit(call),host,gpu)
   if running and time.time()-last>=600:
    for host in sorted({h for _,h,_ in running.values()}):
     meter=dispatch.sample(host);append(WORK/'resources.jsonl',dict(time=time.time(),host=host,event='training_600s_sample',gpu=meter['gpu']))
    last=time.time()
   status(dict(nodes,TRAIN='running'),phase='TRAIN',training_tasks=len(runs)-len(pending)-len(running),training_allowed=True)
   done,_=cf.wait([v[0]for v in running.values()],timeout=600,return_when=cf.FIRST_COMPLETED)if running else(set(),set())
   for name,(f,host,devices)in list(running.items()):
    if f not in done:continue
    del running[name]
    if f.result()!=0:
     fails[name]=fails.get(name,0)+1
     if fails[name]>=3:raise RuntimeError('training repeatedly interrupted; full states preserved')
     pending.append(name)
   if pending and not running:time.sleep(600)
 (PLAN/'results/TRAIN.md').write_text('# 训练端点\n\n全部 '+str(len(runs))+' 个获准端点已完成 3000 步，共 '+str(len(runs)*3000)+' 次有效更新。N 两终点直接复用。\n')
 publish('Publish all gate-qualified correction training endpoints')
 put(WORK/'TRAIN_PUBLISHED',dict(time=time.time()))
 from evaluate import run
 run(budget,nodes)
