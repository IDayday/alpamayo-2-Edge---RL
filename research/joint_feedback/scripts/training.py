"""Durable paired-rank training jobs; new H states, exact original numerical recipe."""
from common import *
import dispatch,shlex

def launch(name,host,gpus):
 d=WORK/'training_jobs'/name/str(time.time_ns());d.mkdir(parents=True)
 exitcode="import json,time,sys;json.dump(dict(rc=int(sys.argv[1]),time=time.time()),open("+repr(str(d/'exit.json'))+",'w'))"
 cmd='source '+shlex.quote(str(WORK/'env'))+';export CUDA_VISIBLE_DEVICES='+','.join(map(str,gpus))+' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1;bash "$P/env.sh" -m torch.distributed.run --standalone --nproc_per_node=2 "$CODE/train.py" '+shlex.quote(name)+';rc=$?;python3 -c '+shlex.quote(exitcode)+' "$rc"'
 rec=dict(name=name,host=host,gpus=gpus,command=cmd,time=time.time(),rank_peak_mib=24000)
 put(d/'launch.json',rec)
 boot="import subprocess;f=open("+repr(str(d/'log'))+",'ab');p=subprocess.Popen(['bash','--noprofile','--norc','-c',"+repr(cmd)+"],stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True);print(p.pid)"
 try:rec['pid']=int(subprocess.check_output(dispatch.SSH+[host,'python3 -c '+shlex.quote(boot)],text=True,timeout=25));put(d/'launch.json',rec)
 except Exception:put(d/'exit.json',dict(rc=255,time=time.time()));raise
 return d

def execute(runs):
 clock=0;last_event=True
 while True:
  guard();pending=[];active=[];finished=[]
  for name in runs:
   if (WORK/'training'/name/'3000.pt').exists():finished.append(name);continue
   jobs=sorted((WORK/'training_jobs'/name).glob('*/launch.json'))
   live=[p for p in jobs if not(p.parent/'exit.json').exists()]
   if live:active.append(js(live[-1]));continue
   failures=[p for p in jobs if js(p.parent/'exit.json')['rc']]
   if len(failures)>=3:raise RuntimeError('Three interrupted training attempts: '+name+'; resume full paired states after diagnosis')
   pending.append(name)
  stage('NS_TRAIN' if all(n.startswith('NS_') for n in runs) else 'JOINT_TRAIN','done' if len(finished)==len(runs) else 'running',phase='TRAIN',counts=dict(training_completed=len(finished),training_running=len(active),training_pending=len(pending)))
  if len(finished)==len(runs):return
  if pending and (last_event or time.time()-clock>=600):
   with lock(dispatch.LEASES/'dispatch.lock',True):
    eligible=[]
    for host in dispatch.hosts():
     try:
      m=dispatch.sample(host)
      ramcmd="python3 -c "+shlex.quote("print(next(int(x.split()[1])for x in open('/proc/meminfo')if x.startswith('MemAvailable:'))//1024)")
      ram=int(subprocess.check_output(dispatch.SSH+[host,ramcmd],text=True,timeout=20))-112640*sum(a['host']==host for a in active)
      cards=[list(map(int,l.split(','))) for l in m['gpu'].splitlines()];cards.sort(key=lambda x:(x[2],-x[1]));eligible.append((sum(x[2] for x in cards)/max(1,len(cards)),-ram,host,cards,ram))
      append(WORK/'resources.jsonl',dict(time=time.time(),host=host,event='training_admission_or_600s_sample',gpu=m['gpu']))
     except Exception as e:append(WORK/'resources.jsonl',dict(time=time.time(),host=host,error=type(e).__name__))
    for _,_,host,cards,ram in sorted(eligible):
     while pending and ram>=112640:
      cc=sorted([c for c in cards if c[1]>=26000],key=lambda x:(x[2],-x[1]))
      if len(cc)<2:break
      gpus=[cc[0][0],cc[1][0]];name=pending.pop(0);launch(name,host,gpus);ram-=112640
      for c in cards:
       if c[0] in gpus:c[1]-=26000
   clock=time.time()
  last_event=False
  # Task status is local; hardware sampling remains at 600 s or placement events.
  live={p for n in runs for p in (WORK/'training_jobs'/n).glob('*/launch.json') if not(p.parent/'exit.json').exists()}
  time.sleep(15)
  if any((p.parent/'exit.json').exists() for p in live):last_event=True
