"""Claim atomic tasks in a long-lived model/renderer lane; retain every technical attempt."""
from common import *
import subprocess as sp,socket,signal,traceback,shutil

def claim_task():
 with lock(WORK/'queue.lock',True):
  guard()
  for name,t in sorted(tasks().items()):
   if t['state']not in ('pending','retry') or t['spec']['kind']=='autonomous':continue
   t.update(state='running',worker=os.uname().nodename,pid=os.getpid(),attempts=t['attempts']+1)
   put(WORK/'tasks'/(name+'.json'),t);return t

def finalize(t,out):
 m=js(out/'results/navsafe_metrics.json');v=m['metrics'];end=m['termination'];ticks=readlines(out/'ticks.jsonl')
 fallback=int(any(k in (out/'eval.log').read_text() for k in ['NAVSAFE_MODEL_FALLBACK','ROUTE_FALLBACK']))
 groups=t['spec'].get('groups',[[f,k] for f,k,a in t['spec']['segments']]);details=[]
 for i,(start,length) in enumerate(groups):
  right=groups[i+1][0] if i+1<len(groups) else 100000
  segment=[x for x in ticks if start<=x['frame']<start+length and x['actor'] not in ['student','prefix','warmup']]
  student={x['frame'] for x in ticks if x['actor']=='student' and start+length<=x['frame']<right}
  details.append(dict(start=start,length=length,actual_ticks=len(segment),student_cycles_after=sum(all(j+k in student for k in range(5)) for j in range(start+length,min(right,ticks[-1]['frame']+1),5))))
 return dict(status='done',scored=int(m['status']=='scored'),fallback=fallback,success=int(v['success']),goal=end['reason']=='goal_reached',contacts=end['collision_count'],fault=int(end['reason']=='contact_at_fault'),comfort=v['comfort'],DS=v['driving_score'],termination=end['reason'],progress=m.get('driving_score_breakdown',{}).get('route_completion_pct'),end=ticks[-1]['frame']+1,segments=details,middle_student=True if len(details)<2 else details[0]['student_cycles_after']>=1,last_student_ticks=sum(x['actor']=='student' and x['frame']>=(groups[-1][0]+groups[-1][1] if groups else 0) for x in ticks),attempt=str(out))

def stop(p):
 if p.poll()is None:
  os.killpg(p.pid,signal.SIGTERM)
  try:p.wait(15)
  except sp.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()

def accepts_task(grant_end,now):return not grant_end or now<grant_end-1800

def run(port):
 def interrupted(*_):raise InterruptedError('lane stopped')
 signal.signal(signal.SIGTERM,interrupted)
 grant_end=float(os.environ.get('H_DEADLINE','0'))
 if grant_end:
  signal.signal(signal.SIGALRM,interrupted);signal.setitimer(signal.ITIMER_REAL,max(.01,grant_end-time.time()-120))
 gpu=os.environ['CUDA_VISIBLE_DEVICES'];work=WORK/'lanes'/str(port);work.mkdir(parents=True,exist_ok=True)
 anchors={a['case']:a for a in js(WORK/'inventory/anchors.json')}
 procs=[]
 env=dict(os.environ,EDGE_SOCKET='/tmp/jfh_'+str(port)+'.sock',CURRENT=str(work/'current.json'),NAVSAFE_NRE_HOME_SUFFIX='jfh_'+str(port),NAVSAFE_NRE_MIN_FREE_MIB='19000',A_PLUGIN=str(P.parent/'plugin'),G_TEACHER=str(PLAN.parents[1]/'rc102/teacher/plugin'))
 if Path(env['EDGE_SOCKET']).exists():Path(env['EDGE_SOCKET']).unlink()
 def start(cmd,name):
  f=open(work/name,'a');p=sp.Popen(cmd,env=env,cwd=P.parent,stdout=f,stderr=sp.STDOUT,start_new_session=True);procs.append(p)
 try:
  start(['bash',os.environ['RENDERER'],'serve',gpu,str(port)],'renderer.log')
  start(['bash',str(P/'env.sh'),str(PLAN/'scripts/resident.py')],'model.log')
  startup_end=time.time()+600
  while not Path(env['EDGE_SOCKET']).exists() or 'Serving on 127.0.0.1:'not in (work/'renderer.log').read_text(errors='ignore'):
   if time.time()>startup_end or any(p.poll()is not None for p in procs):raise RuntimeError('lane startup failed')
   time.sleep(2)
  put(work/'ready.json',dict(time=time.time()))
  idle=time.time()
  while True:
   guard()
   if (work/'DRAIN').exists():return
   if not accepts_task(grant_end,time.time()):return
   t=claim_task()
   if t is None:
    if (WORK/'FINAL.json').exists()or time.time()-idle>1800:return
    time.sleep(5);continue
   idle=time.time();name=t['id'];a=anchors.get(t['spec']['case'])
   if a is None:
    token=sorted(js(Y/'reports/root/rows.json'))[int(t['spec']['case'][1:])-1];a=dict(token=token,root_plans=str(Y/'bank/root/orig'/token/'plan_records.json'),x='P')
   out=WORK/'episodes'/name/str(t['attempts']);out.mkdir(parents=True,exist_ok=True)
   put(work/'current.json',dict(t,out=str(out)));put(out/'spec.json',t['spec'])
   req=dict(token=a['token'],plans=a['root_plans'],switch=-1,K=8,update=2400,schedule=[[0,a['x']]],second=str(out/'second.json'))
   put(out/'request.json',req);put(out/'second.json',dict(req,update=3800))
   local=dict(env,G_FRAMES=str(t['spec']['segments'][0][0]+5 if t['spec']['kind']=='local'else 1200),A_DEST=str(out),G_SPEC=str(out/'spec.json'),G_ROOT_PLANS=a['root_plans'],DRIVERL_REQUEST=str(out/'request.json'))
   try:
    with open(out/'wrapper.log','w')as log:
     proc=sp.Popen(['bash',str(PLAN/'scripts/episode.sh'),str(port),a['token']],env=local,stdout=log,stderr=sp.STDOUT,start_new_session=True)
     try:proc.wait(timeout=3600)
     finally:stop(proc)
    if proc.returncode:raise RuntimeError('episode exit '+str(proc.returncode))
    res=finalize(t,out)
    if outcome(res)=='invalid':raise RuntimeError('invalid native branch')
    t.update(state='done',result=res)
   except Exception:
    text=traceback.format_exc();(out/'error.txt').write_text(text);t['failures']=t.get('failures',0)+1;t.update(state='blocked'if t['failures']>=3 else'retry',error=text[-2500:])
   with lock(WORK/'queue.lock',True):put(WORK/'tasks'/(name+'.json'),t)
 finally:
  for p in procs:stop(p)
if __name__=='__main__':
 with lock(WORK/'leases'/('lane-'+sys.argv[1])):run(int(sys.argv[1]))
