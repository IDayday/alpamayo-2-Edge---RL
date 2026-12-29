"""Parallel materialization of missing independent inputs, with per-request leases."""
from common import *
import dispatch,subprocess,shlex,concurrent.futures as cf

def execute(requests,ordinary=False):
 with lock(WORK/'feature.lock'):
  remaining=[q for q in requests if not(WORK/'labels'/(q['name']+'.json')).exists()]
  for p in(WORK/'lanes').glob('*/launch.json'):(p.parent/'DRAIN').touch()
  attempt=0
  while remaining:
   guard();jobs=[]
   with lock(dispatch.LEASES/'dispatch.lock',True):
    candidates=[]
    for host in dispatch.hosts():
     m=dispatch.sample(host)
     for line in m['gpu'].strip().splitlines():
      gpu,free,load=map(int,line.split(','))
      for replica in range(max(0,(free-2000)//26000)):candidates.append((replica,load,-free,host,gpu))
    candidates.sort()
    if not candidates:time.sleep(600);continue
    grouped={}
    for q in remaining:grouped.setdefault(q['case'],[]).append(q)
    bins=[[] for _ in range(min(len(grouped),len(candidates)))]
    for i,rows in enumerate(grouped.values()):bins[i%len(bins)].extend(rows)
    for (_,_,_,host,gpu),rows in zip(candidates,bins):
     d=WORK/'labels/jobs'/str(time.time_ns());d.mkdir(parents=True)
     path=d/'requests.json';put(path,rows)
     cmd='export H_DEADLINE='+str(dispatch.deadline_for(host))+';source '+shlex.quote(str(WORK/'env'))+';export CUDA_VISIBLE_DEVICES='+str(gpu)+';bash "$P/env.sh" "$CODE/feature_worker.py" '+shlex.quote(str(path))
     put(d/'launch.json',dict(host=host,gpu=gpu,time=time.time(),requests=len(rows),command=cmd));dispatch.claim_resource('feature_'+d.name,host,[gpu],26000,d/'exit.json');jobs.append((host,cmd,d))
   def call(job):
    host,cmd,d=job
    with open(d/'log','a')as log:rc=subprocess.run(dispatch.SSH+[host,cmd],stdout=log,stderr=subprocess.STDOUT).returncode
    put(d/'exit.json',dict(rc=rc,time=time.time()));return rc
   with cf.ThreadPoolExecutor(max_workers=len(jobs))as pool:
    outcomes=list(pool.map(call,jobs))
   remaining=[q for q in remaining if not(WORK/'labels'/(q['name']+'.json')).exists()]
   if remaining and any(outcomes):
    attempt+=1
    if attempt>=3:raise RuntimeError('feature jobs repeatedly failed; original observations and successful labels retained')
 return {q['name']:js(WORK/'labels'/(q['name']+'.json'))for q in requests}
