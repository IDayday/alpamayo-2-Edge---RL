"""Whole evaluation blocks stay on their claimed lane and execute sequentially."""
from common import *
import dispatch,subprocess,shlex,concurrent.futures as cf

def blocks(table,attempt=0):
 pending=[k for k in table if not(WORK/'evaluation'/k/'complete.json').exists()]
 with cf.ThreadPoolExecutor(max_workers=64)as pool:
  futures=[]
  for host in dispatch.hosts():
   if not pending:break
   meter=dispatch.sample(host)
   for line in meter['gpu'].splitlines():
    gpu,free,load=map(int,line.split(','))
    while free>=34000 and pending:
     # Each lane atomically claims complete blocks, never individual arms.
     port=next(x for x in range(30900,31900)if not(WORK/'lanes'/str(x)).exists());(WORK/'lanes'/str(port)).mkdir(parents=True)
     put(WORK/'lanes'/str(port)/'launch.json',dict(host=host,gpu=gpu,port=port,time=time.time(),scope='paired_autonomous'))
     cmd='export G_DEADLINE='+str(dispatch.deadline_for(host))+';source '+shlex.quote(str(WORK/'env'))+';export RENDERER='+shlex.quote(dispatch.renderer_for(host))+' CUDA_VISIBLE_DEVICES='+str(gpu)+';bash "$P/env.sh" "$CODE/eval_worker.py" '+str(port)
     def call(host=host,cmd=cmd,port=port):
      with open(WORK/'lanes'/str(port)/'launch.log','a')as log:rc=subprocess.run(dispatch.SSH+[host,cmd],stdout=log,stderr=subprocess.STDOUT).returncode
      put(WORK/'lanes'/str(port)/'exit.json',dict(rc=rc,time=time.time()));return rc
     futures.append(pool.submit(call));free-=32000;pending.pop()
  if not futures:time.sleep(600)
  for f in cf.as_completed(futures):
   if f.result():append(WORK/'evaluation/recovery.jsonl',dict(time=time.time(),event='lane_error',attempt=attempt))
 if any(not(WORK/'evaluation'/k/'complete.json').exists()for k in table):
  if attempt>=2:raise RuntimeError('paired evaluation repeatedly blocked; completed blocks retained')
  return blocks(table,attempt+1)
