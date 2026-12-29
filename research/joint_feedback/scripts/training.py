"""Durable paired-rank training jobs; new H states, exact original numerical recipe."""
from common import *
import dispatch,shlex

def launch(name,host,gpus):
 d=WORK/'training_jobs'/name/str(time.time_ns());d.mkdir(parents=True)
 exitcode="import json,time,sys;json.dump(dict(rc=int(sys.argv[1]),time=time.time()),open("+repr(str(d/'exit.json'))+",'w'))"
 cmd='source '+shlex.quote(str(WORK/'env'))+';export CUDA_VISIBLE_DEVICES='+','.join(map(str,gpus))+' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1;bash "$P/env.sh" -m torch.distributed.run --standalone --nproc_per_node=2 "$CODE/train.py" '+shlex.quote(name)+';rc=$?;python3 -c '+shlex.quote(exitcode)+' "$rc"'
 rec=dict(name=name,host=host,gpus=gpus,command=cmd,time=time.time(),rank_peak_mib=24000)
 put(d/'launch.json',rec);dispatch.claim_resource('train_'+name+'_'+d.name,host,gpus,24000,d/'exit.json')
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
      cards=[list(map(int,l.split(','))) for l in m['gpu'].splitlines()]
      for card in cards:
       team=[js(p) for p in (WORK/'lanes').glob('*/launch.json') if js(p)['host']==host and js(p)['gpu']==card[0] and not(p.parent/'exit.json').exists()]
       card[1]=dispatch.available_mib(card[1],len(team),dispatch.owned_mib(m,card[0],team),dispatch.RESERVE)
      cards.sort(key=lambda x:(x[2],-x[1]));eligible.append((sum(x[2] for x in cards)/max(1,len(cards)),-ram,host,cards,ram))
      append(WORK/'resources.jsonl',dict(time=time.time(),host=host,event='training_admission_or_600s_sample',gpu=m['gpu']))
     except Exception as e:append(WORK/'resources.jsonl',dict(time=time.time(),host=host,error=type(e).__name__))
    for _,_,host,cards,ram in sorted(eligible):
     while pending and ram>=112640:
      cc=sorted([c for c in cards if c[1]>=26000],key=lambda x:(x[2],-x[1]))
      if len(cc)<2:break
      gpus=[cc[0][0],cc[1][0]];name=pending.pop(0);launch(name,host,gpus);ram-=112640
      for c in cards:
       if c[0] in gpus:c[1]-=26000;c[2]=min(100,c[2]+25)
   clock=time.time()
  if active and time.time()-clock>=600:
   records=readlines(WORK/'resources.jsonl') if (WORK/'resources.jsonl').exists() else []
   for host in sorted({a['host'] for a in active}):
    last_sample=max((r['time'] for r in records if r.get('host')==host and 'gpu' in r),default=0)
    if time.time()-last_sample>=600:
     try:
      meter=dispatch.sample(host);append(WORK/'resources.jsonl',dict(time=time.time(),host=host,event='training_600s_sample',gpu=meter['gpu']))
     except Exception as e:append(WORK/'resources.jsonl',dict(time=time.time(),host=host,error=type(e).__name__))
   clock=time.time()
  last_event=False
  # Task status is local; hardware sampling remains at 600 s or placement events.
  live={p for n in runs for p in (WORK/'training_jobs'/n).glob('*/launch.json') if not(p.parent/'exit.json').exists()}
  time.sleep(15)
  if any((p.parent/'exit.json').exists() for p in live):last_event=True

def export_training(runs):
 """Publish per-step rank aggregates and anonymous checkpoint indices, no private tensors/paths."""
 public={}
 for name in runs:
  d=WORK/'training'/name
  if not(d/'3000.pt').exists():raise RuntimeError('Do not publish a partial endpoint as complete')
  logs=[]
  for rank in (0,1):
   dd={r['k']:r for r in readlines(d/f'steps_rank{rank}.jsonl')}
   if not set(range(1,3001)).issubset(dd):raise RuntimeError('Training step records required for the completed endpoint')
   logs.append(dd)
  series=[]
  for k in range(1,3001):
   values=[p[k] for p in logs];series.append(dict(step=k,loss=sum(x['loss'] for x in values)/2,gnorm=sum(x['gnorm'] for x in values)/2,lr=values[0]['lr'],phase=','.join(map(str,values[0]['phase'])),terms=json.dumps([sum(x['terms'][i] for x in values)/2 for i in range(len(values[0]['terms']))])))
  write_csv(PLAN/'results/training'/(name+'.csv'),series)
  public[name]=dict(step=3000,cursor=3000,ranks=2,committed_checkpoints=[r['step'] for r in readlines(d/'checkpoint_index.jsonl')],initialization='RC102/u10000',optimizer='FP32 fused AdamW, original clock',exact_resume=True)
 put(PLAN/'results/checkpoints.json',public)
 put(PLAN/'results/training_progress.json',dict(committed_steps={n:3000 for n in runs},global_committed_updates=3000*len(runs),terminal_heads=len(runs),stage='published_endpoints',updated=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
 (PLAN/'results/TRAIN.md').write_text('# 实际训练端点\n\n'+str(len(runs))+' 个新头，每头 3000 步，有效更新合计 '+str(3000*len(runs))+'。两份 N 与两份 C 只读复用；所有新头从 RC102/u10000 初始化。每 500 步及终点双 rank 保存参数、FP32 master、AdamW、模式、随机状态与游标。逐步公开表为双 rank 原始数值聚合；全部逐 rank 明细留服务器。\n')
