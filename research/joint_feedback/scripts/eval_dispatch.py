"""Durable native lanes claim whole paired blocks; reconnects preserve lane assignments."""
from common import *
import dispatch,subprocess,shlex

def launch(host,gpu,port,attempt=1):
 guard()
 lane=WORK/'lanes'/str(port);lane.mkdir(parents=True,exist_ok=True)
 rec=dict(host=host,gpu=gpu,port=port,time=time.time(),scope='paired_autonomous',attempt=attempt,reserve=dispatch.RESERVE)
 put(lane/'launch.json',rec);dispatch.claim_resource('lane_'+str(port),host,[gpu],dispatch.RESERVE,lane/'exit.json')
 for name in ['exit.json','ready.json','DRAIN']:(lane/name).unlink(missing_ok=True)
 finish="import sys,time,json;json.dump(dict(rc=int(sys.argv[1]),time=time.time()),open("+repr(str(lane/'exit.json'))+",'w'))"
 cmd='export H_DEADLINE='+str(dispatch.deadline_for(host))+';source '+shlex.quote(str(WORK/'env'))+';export RENDERER='+shlex.quote(dispatch.renderer_for(host))+' CUDA_VISIBLE_DEVICES='+str(gpu)+';cd "$P/..";bash "$P/env.sh" "$CODE/eval_worker.py" '+str(port)+';rc=$?;python3 -c '+shlex.quote(finish)+' "$rc"'
 rec['command']=cmd;put(lane/'launch.json',rec)
 boot="import subprocess;f=open("+repr(str(lane/'launch.log'))+",'ab');p=subprocess.Popen(['bash','--noprofile','--norc','-c',"+repr(cmd)+"],stdout=f,stderr=subprocess.STDOUT,start_new_session=True);print(p.pid)"
 try:rec['pid']=int(subprocess.check_output(dispatch.SSH+[host,'python3 -c '+shlex.quote(boot)],text=True,timeout=25));put(lane/'launch.json',rec)
 except Exception as e:put(lane/'exit.json',dict(rc=255,time=time.time(),error=repr(e)))

def unfinished_for(port,table):
 return [key for key in table if not(WORK/'evaluation'/key/'complete.json').exists()and(WORK/'evaluation'/key/'assignment.json').exists()and js(WORK/'evaluation'/key/'assignment.json')['port']==port]

def blocks(table):
 clock=0;seen_exits=set()
 while True:
  guard()
  pending=[key for key in table if not(WORK/'evaluation'/key/'complete.json').exists()]
  lanes=[js(p)for p in(WORK/'lanes').glob('*/launch.json')if js(p).get('scope')=='paired_autonomous']
  active=[a for a in lanes if not(WORK/'lanes'/str(a['port'])/'exit.json').exists()]
  if not pending:
   if active:time.sleep(2);continue
   return
  event=False
  for a in lanes:
   exitfile=WORK/'lanes'/str(a['port'])/'exit.json'
   if exitfile.exists()and a['port']not in seen_exits:
    event=True;seen_exits.add(a['port'])
    stranded=unfinished_for(a['port'],table)
    if stranded:
     if any(js(WORK/'tasks'/(n+'.json'))['state']=='blocked'for k in stranded for n in js(WORK/'evaluation'/k/'tasks.json')):raise RuntimeError('paired lane has a repeated technical failure; repair and resume its original port')
     if a['host']not in dispatch.hosts():raise RuntimeError('paired lane resource grant expired; partial block retained for explicit recovery')
     if a.get('attempt',1)>=3:raise RuntimeError('paired lane interrupted repeatedly; partial blocks retained')
     launch(a['host'],a['gpu'],a['port'],a.get('attempt',1)+1);seen_exits.discard(a['port'])
  unassigned=[key for key in pending if not(WORK/'evaluation'/key/'assignment.json').exists() or js(WORK/'evaluation'/key/'assignment.json')['port']=='eligible_pool']
  routine_due=time.time()-clock>=600
  if routine_due or(event and unassigned):
   clock=time.time()
   active=[js(p)for p in(WORK/'lanes').glob('*/launch.json')if js(p).get('scope')=='paired_autonomous'and not(p.parent/'exit.json').exists()]
   with lock(dispatch.LEASES/'dispatch.lock',True):
    candidates=[]
    targets=dispatch.hosts()if unassigned else sorted({a['host']for a in active})
    for host in targets:
     try:m=dispatch.sample(host)
     except Exception as e:append(WORK/'evaluation/runtime_errors.jsonl',dict(time=time.time(),event='resource_unavailable',error=type(e).__name__));continue
     append(WORK/'resources.jsonl',dict(time=time.time(),host=host,event='evaluation_600s_or_lane_exit_sample',gpu=m['gpu']))
     for line in m['gpu'].strip().splitlines():
      gpu,free,load=map(int,line.split(','));team=[a for a in active if a['host']==host and a['gpu']==gpu];left=dispatch.available_mib(free,len(team),dispatch.owned_mib(m,gpu,team),dispatch.RESERVE)
      for replica in range(max(0,(left-dispatch.MARGIN)//dispatch.RESERVE)):candidates.append((replica,load+dispatch.resource_penalty(m),-free,host,gpu))
    for _,_,_,host,gpu in sorted(candidates,key=lambda c:(min(100,c[1]+15*c[0]),c[0],c[2]))[:max(0,len(pending)-len(active))if unassigned else 0]:
     port=next(x for x in range(33100,34100)if not(WORK/'lanes'/str(x)).exists());launch(host,gpu,port)
  status(dict(js(WORK/'status.json')['nodes'],TRAIN='done',EVAL='running'),phase='EVAL',evaluation_blocks_done=len(table)-len(pending),evaluation_blocks_total=len(table),unassigned_blocks=len(unassigned),active_lanes=len(active),training_allowed=False)
  time.sleep(15)
