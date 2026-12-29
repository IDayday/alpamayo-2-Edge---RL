"""H-only state, atomic publications and leases. Historical directories are read-only."""
import os, sys, json, time, tempfile, fcntl, csv, subprocess, shlex
from pathlib import Path
from contextlib import contextmanager
PLAN=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PLAN))
import rules
if 'H_WORK' not in os.environ:
 p=Path.home()/'.config/alpamayo_joint_feedback/runtime.json'
 if not p.exists(): raise RuntimeError('H runtime pointer is not configured')
 raw=subprocess.check_output(['bash','--noprofile','--norc','-c','source '+shlex.quote(json.loads(p.read_text())['env'])+'; env -0'])
 os.environ.update(dict(s.decode().split('=',1) for s in raw.split(b'\0') if b'=' in s))
WORK=Path(os.environ['H_WORK']); G=Path(os.environ['G_OLD']); SV=Path(os.environ['SV_OLD_O']); P=Path(os.environ['P']); Y=Path(os.environ['Y'])
if WORK in G.parents or G in WORK.parents or WORK==G: raise RuntimeError('Historical and H workspaces must be disjoint')
def js(p): return json.loads(Path(p).read_text())
def put(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with tempfile.NamedTemporaryFile('w',dir=p.parent,delete=False) as f:
  json.dump(x,f,ensure_ascii=False,allow_nan=False,indent=2);f.flush();os.fsync(f.fileno())
 os.replace(f.name,p)
def append(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('a') as f: fcntl.flock(f,fcntl.LOCK_EX);f.write(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n')
@contextmanager
def lock(p,wait=False):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX|(0 if wait else fcntl.LOCK_NB));yield f

def pause_requested():
 if any((WORK/s).exists() for s in ('PAUSE','STOP','ABORT')):return True
 policy=Path(os.environ.get('H_POLICY_FILE','/mnt/project/server_dispatch_policy.json'))
 if policy.is_file():
  hold=js(policy).get('task_holds',{}).get('alpamayo_joint_feedback_H',{})
  if hold.get('status')=='PAUSED_BY_USER':return True
 return False

def guard():
 if pause_requested():raise InterruptedError('H study paused')
def stage(name,value,**extra):
 with lock(WORK/'status.lock',True):
  state=js(WORK/'status.json') if (WORK/'status.json').exists() else dict(study='H',nodes={})
  state['nodes'][name]=value;state.update(extra,updated=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
  put(WORK/'status.json',state)
  # Explicit public summary; paths, identities and row records never enter public state.
  public={k:state[k] for k in ('study','nodes','updated','phase','budget','counts','blockers') if k in state}
  put(PLAN/'results/status.json',public)
  (PLAN/'results/progress.md').write_text('# 执行进度\n\n'+public['updated']+'\n\n'+'\n'.join('- '+k+'：'+str(v) for k,v in public['nodes'].items())+'\n')
  return state

def publish(message):
 repo=PLAN.parents[1]
 with lock(WORK/'publication.lock',True):
  for cmd in (['git','add','--','research/joint_feedback'],['git','commit','-m',message]):
   r=subprocess.run(cmd,cwd=repo,capture_output=True,text=True)
   append(WORK/'publications.jsonl',dict(time=time.time(),command=cmd,rc=r.returncode,stdout=r.stdout,stderr=r.stderr))
   if r.returncode and not(cmd[1]=='commit' and 'nothing to commit' in r.stdout):raise RuntimeError('H publication commit failed')
  for _ in range(4):
   r=subprocess.run(['git','push','origin','main'],cwd=repo,capture_output=True,text=True)
   append(WORK/'publications.jsonl',dict(time=time.time(),command='push',rc=r.returncode,stdout=r.stdout,stderr=r.stderr))
   if not r.returncode:return
   if 'rejected' in r.stderr:
    r=subprocess.run(['git','pull','--rebase','origin','main'],cwd=repo,capture_output=True,text=True)
    if r.returncode:break
   else:time.sleep(5)
  raise RuntimeError('H publication pending; retain computations and retry publication')

def tasks():return {p.stem:js(p) for p in (WORK/'tasks').glob('*.json')}
def result(name):
 if name.startswith('old:'):return js(G/'tasks'/(name[4:]+'.json')).get('result')
 t=js(WORK/'tasks'/(name+'.json'))
 return result(t['target']) if t['state']=='alias' else t.get('result') if t['state']=='done' else None

def outcome(r):
 if not r or r.get('status')!='done' or r.get('fallback') or not r.get('scored'):return 'invalid'
 if not r['success']:return 'F'
 complete=all(x['actual_ticks']==x['length'] and x['student_cycles_after']>=1 for x in r.get('segments',[]))
 return 'Q' if r['goal'] and r['contacts']==0 and r['DS']>=80 and r['comfort']>=.8 and complete and r.get('middle_student',True) else 'other'

def enqueue(spec):
 with lock(WORK/'queue.lock',True):
  ts=tasks()
  for n,t in ts.items():
   if t['spec']==spec:return n
  n=f'h{len(ts):05d}';put(WORK/'tasks'/(n+'.json'),dict(id=n,spec=spec,state='pending',attempts=0));return n

def readlines(p):
 with Path(p).open() as f:return [json.loads(l) for l in f if l.strip()]
def write_csv(p,rows):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 if not rows:return
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def available_mib(free,count,owned,reserve=20000):return free-max(0,reserve*count-owned)
def status(nodes,**extra):
 s=js(WORK/'status.json') if (WORK/'status.json').exists() else dict(study='H',nodes={})
 s['nodes'].update(nodes);put(WORK/'status.json',s)
 public_extra={k:v for k,v in extra.items() if k in ['phase','budget','counts']}
 if 'evaluation_blocks_done' in extra:public_extra['counts']={k:extra[k] for k in ['evaluation_blocks_done','evaluation_blocks_total','unassigned_blocks','active_lanes'] if k in extra}
 return stage('RUNTIME','active',**public_extra)

def head_source(head):
 if head=='A':return js(P/'rcsd/rc102_long_1221/train/u10000/policy.json')['snapshot']
 return js(WORK/'frozen/heads.json')[head]['source']

def action_offset(spec,frame):
 switch=spec.get('switch')
 return rules.VALIDATION_OFFSET if spec['flow']=='v' and (switch is None or frame>=switch) else 0
