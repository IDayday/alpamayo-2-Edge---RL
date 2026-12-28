"""Independent state, task leases and atomic publications for G1–G3."""
import os,sys,json,time,tempfile,fcntl,csv
from pathlib import Path
from contextlib import contextmanager
PLAN=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PLAN))
import design
if 'G_WORK'not in os.environ:
 import subprocess,shlex
 pointer=Path.home()/'.config/alpamayo_closed_loop_correction/runtime.json'
 if not pointer.exists():raise RuntimeError('Set G_WORK and source its private env before executing this study')
 envfile=json.loads(pointer.read_text())['env']
 raw=subprocess.check_output(['bash','--noprofile','--norc','-c','source '+shlex.quote(envfile)+'; env -0'])
 os.environ.update(dict(x.decode().split('=',1)for x in raw.split(b'\0')if b'='in x))
WORK=Path(os.environ['G_WORK'])
Y=Path(os.environ['Y']);P=Path(os.environ['P']);SV=Path(os.environ['SV_OLD_O'])
def js(p):return json.loads(Path(p).read_text())
def available_mib(free,count,owned,reserve=32000):return free-max(0,reserve*count-owned)
def put(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with tempfile.NamedTemporaryFile('w',dir=p.parent,delete=False)as f:json.dump(x,f,ensure_ascii=False,allow_nan=False,indent=2);f.flush();os.fsync(f.fileno())
 os.replace(f.name,p)
def append(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('a')as f:fcntl.flock(f,fcntl.LOCK_EX);f.write(json.dumps(x,allow_nan=False)+'\n')
def guard():
 if any((WORK/s).exists()for s in ('STOP','PAUSE','ABORT')):raise InterruptedError('study paused')
@contextmanager
def lock(p,wait=False):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('a')as f:
  fcntl.flock(f,fcntl.LOCK_EX|(0 if wait else fcntl.LOCK_NB));yield f

def tasks():return {p.stem:js(p) for p in (WORK/'tasks').glob('*.json')}
def enqueue(case,flow,segments,kind='intervention',switch=None,head='A'):
 # Full canonical inputs are the alias key. No digest or checksum is used.
 spec=dict(case=case,flow=flow,segments=segments,switch=switch,kind=kind,parent='RC102/u10000',eval_seed=0)
 if head!='A':spec['head']=head
 with lock(WORK/'queue.lock',True):
  old=tasks()
  for name,t in old.items():
   if t['spec']==spec:return name
  name=f'g{len(old):05d}';put(WORK/'tasks'/(name+'.json'),dict(id=name,state='pending',spec=spec,attempts=0));return name

def result(name):
 p=WORK/'tasks'/(name+'.json')
 if not p.exists():return None
 t=js(p)
 if t['state']=='alias':return result(t['target'])
 return t.get('result') if t['state']=='done'else None

def outcome(r):
 if not r or r.get('status')!='done' or r.get('fallback') or not r.get('scored'):return 'invalid'
 if not r['success']:return 'F'
 complete=all(x['actual_ticks']==x['length'] and x['student_cycles_after']>=1 for x in r['segments'])
 if r['goal'] and r['contacts']==0 and r['DS']>=80 and r['comfort']>=.8 and complete and r.get('middle_student',True):return 'Q'
 return 'other'

def status(nodes,**extra):
 state=dict(updated=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),nodes=nodes,**extra)
 put(WORK/'status.json',state);put(PLAN/'results/status.json',state)
 text='# 执行进度\n\n'+state['updated']+'\n\n'+'\n'.join('- '+k+'　'+str(v)for k,v in nodes.items())+'\n'
 (PLAN/'results/progress.md').write_text(text)

def publish(message):
 import subprocess
 repo=PLAN.parents[1]
 for cmd in (['git','add','--','research/closed_loop_correction'],['git','commit','-m',message]):
  r=subprocess.run(cmd,cwd=repo,capture_output=True,text=True)
  if r.returncode and not(cmd[1]=='commit' and 'nothing to commit'in r.stdout):raise RuntimeError(r.stderr or r.stdout)
 for attempt in range(3):
  r=subprocess.run(['git','push','origin','main'],cwd=repo,capture_output=True,text=True)
  if not r.returncode:return
  if 'rejected' in r.stderr:
   r=subprocess.run(['git','pull','--rebase','origin','main'],cwd=repo,capture_output=True,text=True)
   if r.returncode:break
  else:time.sleep(5)
 raise RuntimeError('publication pending; see private publication log')
